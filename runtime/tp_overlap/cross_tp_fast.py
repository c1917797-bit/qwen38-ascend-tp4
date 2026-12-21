# SPDX-License-Identifier: Apache-2.0
"""Optional prefill O-projection scheduling for the pinned cross_tp.py.

Place next to cross_tp.py and use `import cross_tp_fast as cross_tp` at
the normal install site. For the wave schedule, use Q38_TP_IMPL=cross,
Q38_TP_CHUNK=2688, Q38_TP_MIN=3072 and Q38_TP_FAST=wave.

Q38_TP_FAST=off   original cross schedule (default)
Q38_TP_FAST=pack  original collective sizes, one O GEMM after the first
Q38_TP_FAST=skew  same two O GEMMs, earlier first collective for 4K/8K

Q38_TP_FAST=tri   for 6400..8064 rows, use two 2048 edges and a larger middle.
The middle uses the saved communication time for a large dense MLP GEMM.
The smaller final transfer reduces the uncovered communication tail.

Q38_TP_FAST=wave  keep tri shapes. Enqueue D0 reduction before O2 for
three-piece groups. This exposes O2 to the middle postnorm and MLP
and lets the first completed down tile start its reduction early.
Two-piece groups retain the tri order. When postnorm returns new residual
buffers, submit their concatenation before waiting for down reductions.
Q38_POST=off retains the original schedule. For wave or tri, set it to
an exact verified 0..7 mode from probe_add5120.py or a v2 buffer code
such as v2:ab. Verify all four TP tensors in arm 4 before timing.
"""
import importlib.util
import os
from collections import deque
from pathlib import Path


def _tri(rows,limit,ordinary):
    # Keep the first O and final Down short. Give the middle GEMM
    # a multiple of 128 rows on pure prefill. Never pad mixed rows.
    if limit==2688 and os.getenv("Q38_EDGES","off") in ("next","next2"):
        if rows==3584 and os.environ["Q38_EDGES"]=="next":
            return [slice(0,1152),slice(1152,2432),slice(2432,rows)]
        if 6400<=rows<=8064:
            policy=os.environ["Q38_PARTS"]
            if policy=="aligned":
                # Keep the first two MLP tiles and their combined QKV(Z)
                # prefix aligned, putting all mixed rows into the tail.
                # Round the tail down, so its physical tile count stays bounded.
                left,cap=(1408, 2816) if rows>=7680 else (1280, 2560)
                right=cap-((-rows)%128)
                assert (rows-right)%128==0 and rows-left-right>=2432
            elif policy=="asym":
                left,right=(1408,2816) if rows>=7680 else (1280,2560)
            elif policy=="mid":
                left,right=(1536,2560) if rows>=7680 else (1408,2304)
            elif policy=="early":
                left,right=(1280,2944) if rows>=7680 else (1152,2688)
            else:
                assert policy=="same"
                left,right=(1792,2048) if rows>=7680 else (1664,1792)
            return [slice(0,left),slice(left,rows-right),slice(rows-right,rows)]
        return ordinary(rows,limit)
    if limit==2688 and os.getenv("Q38_EDGES","off")!="off":
        first,tail=map(int,os.environ["Q38_EDGES"].split(","))
        if not (1280<=first<=2048 and 1280<=tail<=2048 and first%128==tail%128==0):
            raise RuntimeError("unqualified edge")
        if 6400<=rows<=8064:
            return [slice(0,first),slice(first,rows-tail),slice(rows-tail,rows)]
        if rows==3584:
            return [slice(0,rows-tail),slice(rows-tail,rows)]
    if limit==2688 and 6400 <= rows <= 8064:
        return [slice(0,2048),slice(2048,rows-2048),slice(rows-2048,rows)]
    return ordinary(rows,limit)


def _skew(rows, limit, ordinary):
    if limit == 2048 and rows in (3968, 4096):
        bounds = (0, 1024, rows - 1280, rows)
    elif limit == 2048 and rows in (8064, 8192):
        bounds = (0, 1536, 3584, rows - 2048, rows)
    else:
        return ordinary(rows, limit)
    return [slice(a, b) for a, b in zip(bounds, bounds[1:])]


def _sum(base, torch, view, group):
    handle = torch.distributed.all_reduce(
        view, op=torch.distributed.ReduceOp.SUM, group=group, async_op=True)
    base._need(handle is not None, "missing HCCL work handle")
    return handle


def _enqueue_out(base, torch, pieces, x, wt, proj, group, work, interleave):
    # Start AR_0 as early as possible. While it runs, compute all remaining
    # O rows in one GEMM into the disjoint suffix of the same allocation.
    first = pieces[0]
    work.append(base._reduce(torch, x[first], wt, proj[first], group))
    if len(pieces) == 1:
        return
    tail = slice(first.stop, len(x))
    dst = proj[tail]
    y = torch.mm(x[tail], wt, out=dst)
    base._need(y.data_ptr() == dst.data_ptr() and y.is_contiguous()
               and y.shape == dst.shape and y.dtype == torch.bfloat16,
               "changed packed mm destination")
    for sl in (pieces[1:2] if interleave else pieces[1:]):
        work.append(_sum(base, torch, proj[sl], group))


def _wave(base, torch, layer, project, x, residual, group, limit, verify, *, wave=False, postop=None, counts=None):
    pieces = base._slices(len(x), limit)
    proj = x.new_empty(residual.shape)
    down = x.new_empty(residual.shape)
    wt = layer.mlp.down_proj.weight.t()
    interleave = wave and len(pieces) == 3
    # The O reduction must be joined before its corresponding postnorm.
    # D reductions cannot share this queue once D0 is issued ahead of O2.
    projected, reduced = deque(), deque()
    residuals, posts = [], []
    alias = True
    target = None
    if postop is not None:
        # Direct Ascend C writes to a new complete residual. Native v2
        # consumes existing buffers in-place. Preserve O for arm 4.
        target = residual if postop.v2 else x.new_empty(residual.shape)
    try:
        _enqueue_out(base, torch, pieces, x, project.weight.t(), proj, group, projected, interleave)
        for i, sl in enumerate(pieces):
            base._wait(projected)
            part = proj[sl]
            r = residual[sl]
            value = base._attn_scale(layer, part.clone() if verify else part)
            if postop is None:
                post, updated = layer.post_attention_layernorm(value, r)
            else:
                dst = None if postop.v2 else target[sl]
                post, updated = base._handoff.direct.post(layer.post_attention_layernorm, value, r, dst)
                if verify:
                    counts[f"4/cross/post5120/{postop.mode}/{len(x)}"] += 1
                    counts[f"4/cross/post5120_rows/{postop.mode}/{len(x)}"] += len(r)
            base._need(updated.shape == r.shape and updated.dtype == r.dtype
                       and updated.device == r.device, "unexpected residual")
            expected = r if target is None or postop.v2 else dst
            alias = alias and expected.data_ptr() == updated.data_ptr() and expected.stride() == updated.stride()
            if postop is not None and (not postop.v2 or postop.reuses_residual):
                base._need(alias, "unexpected Add5120 residual storage")
            residuals.append(updated)
            if verify:
                posts.append(post.clone())
            gate_up, bias = layer.mlp.gate_up_proj(post)
            base._need(bias is None, "unexpected gate-up bias")
            reduced.append(base._reduce(torch, layer.mlp.act_fn(gate_up), wt, down[sl], group))
            # gate_up and post are stream-local temporaries. Release their
            # Python references now, before the next gate_up GEMM allocates.
            # All asynchronous reductions use slices of the long-lived
            # proj/down buffers and retain their original wait handles.
            del gate_up, post, value, updated, part, r
            if interleave and i == 0:
                # The packed O GEMM already wrote this disjoint suffix.
                # All ranks submit O0 O1 D0 O2 D1 D2 in this fixed order.
                projected.append(_sum(base, torch, proj[pieces[2]], group))
        if wave:
            # At this point all O reductions have joined. The residual is
            # independent of the down projection, so enqueue this copy while
            # the last down SUM may still be running.
            res = (residual if target is None else target) if alias else torch.cat(residuals, dim=0)
            if base._handoff is not None:
                base._handoff.produce(base, torch, layer, pieces, down, res, reduced, postop)
    finally:
        try:
            base._join(projected)
        finally:
            base._join(reduced)
    if not wave:
        res = (residual if target is None else target) if alias else torch.cat(residuals, dim=0)
    return proj, torch.cat(posts, dim=0) if verify else None, res, down


def _variant(mode, *, postop=None, counts=None):
    # Use a private copy of the exact sibling release so the original
    # module, other imports, and previously installed workers stay intact.
    path = Path(__file__).with_name("cross_tp.py")
    spec = importlib.util.spec_from_file_location("_q38_cross_schedule", path)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    base._need(mode in ("off", "pack", "skew", "tri", "wave"), "unsupported Q38_TP_FAST")
    if mode in ("tri", "wave"):
        ordinary = base._slices
        base._slices = lambda rows, limit: _tri(rows,limit,ordinary)
    if mode == "skew":
        ordinary = base._slices
        base._slices = lambda rows, limit: _skew(rows, limit, ordinary)
    if postop is not None:
        base._need(mode in ("tri", "wave") and counts is not None, "invalid Add5120 configuration")
    if mode != "off":
        base._wave = lambda *args: _wave(base, *args, wave=mode == "wave", postop=postop, counts=counts)
    return base


class Direct:
    """Static weights in an inference process. No change to graph capture or replay policy."""
    def __init__(self, base, hooks, postop, torch, mode):
        self.base=base
        self.hooks=hooks
        self.postop=postop
        self.torch=torch
        self.gamma={}
        self.mode=mode
        self.seen=set()
        self.history=False
        self.decode_stream=self.decode_pool=None
        self.bs=int(os.environ["Q38_BATCH"])

    def scale(self, norm):
        if norm not in self.gamma:
            self.base._need(getattr(norm,"bias",None) is None and not getattr(norm,"bias_loaded",False),
                            "unexpected RMSNorm bias")
            self.gamma[norm]=(norm.weight,1.0+norm.weight,float(norm.variance_epsilon))
        weight,gamma,eps=self.gamma[norm]
        self.base._need(weight is norm.weight and 0<eps<1, "changed normalization")
        return gamma,eps

    def post(self, norm, a, residual, dest):
        gamma,eps=self.scale(norm)
        y=self.torch.empty_like(a)
        self.postop.op(a,residual,gamma,y,dest,2,eps)
        return y,dest

    def register(self, layer, first):
        if layer in self.seen:return
        self.seen.add(layer)
        if self.mode=="cache":return
        import six_dispatch
        torch=self.torch
        hooks=self.hooks
        full=layer.layer_type=="full_attention"
        bs=self.bs
        def attach(norm, role):
            original=norm.forward
            ready=set()
            target=None
            def call(x,*args,**kw):
                nonlocal target
                mode=hooks.control[hooks.control[0]]
                if (self.history or mode not in (3,4) or hooks.reference or hooks.capturing or not args
                        or args[0] is None or x.ndim!=2 or len(x)>=3072):
                    return original(x,*args,**kw)
                n=len(x)
                decode=full and n==bs and role=="in"
                if (n==bs and not decode) or (not decode and self.mode=="decode"):
                    return original(x,*args,**kw)
                r=args[0]
                self.base._need(len(args)==1 and not kw and x.shape==r.shape and
                                x.shape==(n,5120) and x.dtype==r.dtype==torch.bfloat16 and
                                torch.is_inference_mode_enabled(), "small norm layout")
                gamma,eps=self.scale(norm)
                if decode:
                    assert bs==1
                    g=six_dispatch.graphs[layer.self_attn]
                    if target is None:
                        from decode25 import Decode
                        assert mode==4
                        if self.decode_stream is None:
                            self.decode_stream=torch.npu.Stream()
                            self.decode_pool=torch.npu.graph_pool_handle()
                        target=Decode(self.base,hooks,torch,g,self.postop.op,gamma,eps,
                                      self.decode_stream,self.decode_pool)
                    self.base._need(g is target.old,"changed shared prefix")
                    return target.stage(x,r,mode,original)
                else:
                    y,dst=torch.empty_like(x),torch.empty_like(r)
                if mode==4:
                    ready.discard(n)
                    ref=original(x.clone(),r.clone())
                else:
                    self.base._need(n in ready, "unverified small normalization")
                # The 910B release selects its short-row route on the
                # complete 2-D input, not on token shards of a long layer.
                # It rounds the residual to BF16 *before* computing RMS.
                self.postop.op(x,r,gamma,y,dst,3 if n<=512 else 2,eps)
                if mode==4:
                    hooks.counts[f"4/cross/round/{3 if n<=512 else 2}/{n}"]+=1
                    tag="bind" if decode else role
                    hooks.compare(f"direct/{tag}/{n}",(y,dst),ref)
                    hooks.counts[f"4/cross/direct/{tag}/{n}"]+=1
                    ready.add(n)
                return y,dst
            norm.forward=call
        if not first:attach(layer.input_layernorm,"in")
        if self.mode=="direct":attach(layer.post_attention_layernorm,"post")


class InputHandoff:
    """Issue next input AddRMSNorm for the ready prefix before joining last Down.
    The original activation and residual still flow through the release decoder.
    A handoff is one use, bound to these exact tensors and the successor layer.
    """
    def __init__(self):
        self.layers=[]
        self.following={}
        self.pending=None
        self.i=0

    def observe(self, layer, first):
        if first:
            assert self.i in (0,64)
            self.i=0
        if len(self.layers)==self.i:
            assert self.i < 64 and layer not in self.layers
            self.layers.append(layer)
            if self.i:
                self.following[self.layers[-2]]=layer
        assert layer is self.layers[self.i]
        self.i+=1
        self.projections.register(layer, first)
        self.direct.register(layer, first)

    def produce(self, base, torch, layer, pieces, down, residual, reduced, post):
        base._need(self.pending is None and self.i==64 and layer in self.layers,
                   "incomplete decoder ordering")
        if layer is self.layers[-1]:
            return
        base._need(not layer.layer_scale and len(pieces)>=2 and len(reduced)==len(pieces),
                   "unsupported handoff layout")
        nxt=self.following[layer]
        norm=nxt.input_layernorm
        base._need(post.mode==2 and post.gemma and getattr(norm,"bias",None) is None
                   and not getattr(norm,"bias_loaded",False) and 0<float(norm.variance_epsilon)<1,
                   "unexpected next layer normalization")
        gamma,_=self.direct.scale(norm)
        h=torch.empty_like(down)
        r=torch.empty_like(residual)
        split=pieces[-1].start
        while len(reduced)>1:
            base._wait(reduced)
        # Work.wait introduces the corresponding dependency on this stream.
        # Neither the first launch nor its writes touch the in-flight strip.
        post.op(down[:split],residual[:split],gamma,h[:split],r[:split],2,float(norm.variance_epsilon))
        self.projections.begin(torch,nxt,h,split)
        base._wait(reduced)
        post.op(down[split:],residual[split:],gamma,h[split:],r[split:],2,float(norm.variance_epsilon))
        self.projections.end(torch,nxt,h,split)
        self.pending=(nxt,down,residual,h,r)

    def consume(self, layer, x, residual, hooks, verify):
        pair,self.pending=self.pending,None
        if pair is None:
            assert layer is self.layers[0] and residual is None
            return
        nxt,old,res,h,r=pair
        assert nxt is layer and old is x and res is residual and not hooks.reference
        if verify:
            want_h,want_r=layer.input_layernorm(x.clone(),residual.clone())
            hooks.compare(f"input5120/h/{len(x)}",h,want_h)
            hooks.compare(f"input5120/r/{len(x)}",r,want_r)
            hooks.counts[f"4/cross/input5120/{len(x)}"]+=1
        return h,r


def install():
    import six_hooks as hooks
    import v21tri
    from stage_norm.add5120 import Post5120
    from history import cross_tp_fast as v22
    from ahead23 import Projections
    from stage_norm.add5120 import Post5120 as Legacy
    if os.environ["Q38_NORM23"]=="two":
        from norm23.add5120 import Post5120
    else:
        assert os.environ["Q38_NORM23"]=="one"
    mode = os.environ["Q38_TP_FAST"]
    selected = os.getenv("Q38_POST", "off")
    postop = None if selected=="off" else Post5120(selected,gemma=True)
    assert os.environ["Q38_WIDE"]=="1"
    from n40.add5120 import Post5120 as Wide
    original_op=postop.op
    more_cores=Wide(selected,gemma=True).op
    from norm30.add5120 import Post5120 as Pipeline
    alternate=Pipeline(2).op
    def select(a,b,g,y,r,mode,eps):
        n=a.shape[0]
        if n in (5248,):
            assert mode==2
            if hooks.control[hooks.control[0]]==4:
                hooks.counts[f"4/pair30/{n}"]+=1
            return alternate(a,b,g,y,r,mode,eps)
        if n==1280 or n==2560:
            if hooks.control[hooks.control[0]]==4:
                hooks.counts[f"4/cross/aiv40/{n}"]+=1
            return more_cores(a,b,g,y,r,mode,eps)
        return original_op(a,b,g,y,r,mode,eps)
    postop.op=select
    live=_variant(mode,postop=postop,counts=hooks.counts)
    previous=v21tri._variant("tri")
    if os.getenv("Q38_EDGES") in ("next","next2"):
        live._need(mode=="wave" and selected=="2","handoff requires mode 2")
        import torch
        live._handoff=InputHandoff()
        live._handoff.direct=Direct(live,hooks,postop,torch,os.environ["Q38_DETAIL"])
        live._handoff.projections=Projections(hooks,os.environ["Q38_LOOKAHEAD"])
        d22=v22._variant("wave",postop=Legacy("2",gemma=True),counts=hooks.counts)
        live._prior_handoff=d22._handoff=v22.InputHandoff()
    candidate=live._wave
    # Bound unfinished large prefill tails for both wave arms. The reference
    # (arm 5) and operator-only arm never enter this path. Each event guards
    # a completed Down SUM, next-layer prefix and the residual handoff.
    pending=deque()
    def before():
        if len(pending)>=2:
            pending.popleft().synchronize()

    def after(torch):
        end=torch.npu.Event()
        end.record(torch.npu.current_stream())
        pending.append(end)

    def choose(torch, layer, project, x, residual, group, limit, verify):
        raw=hooks.control[hooks.control[0]]
        args=(torch,layer,project,x)
        if raw==21:
            live._need(not verify,"unexpected prior verification slot")
            before()
            result=d22._wave(*args,residual,group,limit,False)
            after(torch)
            return result
        live._need(raw in (3,4),"unexpected TP slot")
        if verify:
            # One attention call, independent private buffers for both tails.
            direct=live._handoff.direct
            assert not direct.history
            direct.history=True
            try:
                prior=previous._wave(*args,residual.clone(),group,limit,True)
            finally:
                direct.history=False
        before()
        actual=candidate(*args,residual,group,limit,verify)
        after(torch)
        if verify: hooks.counts[f"4/cross/bounded/{len(x)}"]+=1
        if verify:
            for field,y,ref in zip(("out","post","residual","down"),actual,prior):
                hooks.compare(f"v21/{field}/{len(x)}",y,ref)
            hooks.counts[f"4/cross/checkprior/{len(x)}"]+=1
        return actual
    live._wave=choose
    if os.environ["Q38_SMALLTAIL"]=="1":
        import six_dispatch,downstream,sys
        from tail24 import exact as small
        module=sys.modules["vllm_ascend.patch.worker.patch_qwen3_5"]
        installed=small.install(module,six_dispatch.dispatch,six_dispatch.BS,hooks,downstream.bind,torch)
        assert bool(installed)==(six_dispatch.BS==32)
    else:
        assert os.environ["Q38_SMALLTAIL"]=="0"
    ok=live.install()
    import pipe_flow as edge
    edge.install(module,live,torch,hooks,postop,six_dispatch.BS)
    if six_dispatch.BS==32:
        import gdn30
        gdn30.install(module,live,torch,hooks)
    if os.getenv("Q38_PROFILE_STEP")=="1":
        import profile_step
        base=profile_step.describe
        def describe(layer,width):
            from vllm.forward_context import get_forward_context
            assert layer.layer_type=="linear_attention"
            m=get_forward_context().attn_metadata[layer.linear_attn.prefix]
            if int(m.num_prefills):return base(layer,width)
            assert int(m.num_decodes)==int(m.num_decode_tokens)==int(m.num_actual_tokens)==width
            assert not m.num_spec_decodes
            return dict(tokens=width,actual_tokens=width,prefill_tokens=0,
                        num_prefills=0,num_decodes=width,phase="decode")
        profile_step.describe=describe
    return ok
