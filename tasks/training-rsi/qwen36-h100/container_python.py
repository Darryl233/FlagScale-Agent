#!/root/miniconda3/envs/flagscale-train/bin/python -I
"""Container-only interpreter wrapper for this image on the old Docker hosts.

The inherited sandbox still applies. An extra process-local filter rejects clone3
with ENOSYS, allowing glibc to use its existing pthread fallback. Nothing changes
on the host or for processes outside this interpreter and its children.
"""

import ctypes
import errno
import os
import sys


def install_thread_compatibility():
    seccomp = ctypes.CDLL("libseccomp.so.2")
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_rule_add.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    syscall = seccomp.seccomp_syscall_resolve_name(b"clone3")
    if syscall < 0:
        raise RuntimeError("unknown clone3 syscall")
    # Keep existing filters and add exactly one errno rule.
    ctx = seccomp.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError("seccomp_init failed")
    try:
        deny = 0x00050000 | errno.ENOSYS  # SCMP_ACT_ERRNO
        if seccomp.seccomp_rule_add(ctx, deny, syscall, 0) or seccomp.seccomp_load(ctx):
            raise RuntimeError("cannot install additional clone3 denial")
    finally:
        seccomp.seccomp_release(ctx)


if __name__ == "__main__":
    install_thread_compatibility()
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
