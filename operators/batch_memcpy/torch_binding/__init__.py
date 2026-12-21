"""Entry point for batch_memcpy with its own build runtime on sys.path."""
from ascend.adapter import Copy

batch_memcpy_kernel = Copy("b")
