"""Linux change detection for one verified local vLLM release during startup.

The startup owner polls the same queue until all scheduler instances are ready.
"""
import ctypes
import os
from pathlib import Path
import select
import sys


class ReleaseWatch:
    def __init__(self, root, fd):
        self.root = root
        self.fd = fd
        self.device_inode = self._identity()
        self.linked_files = {}

    def _identity(self):
        st = self.root.stat()
        return st.st_dev, st.st_ino

    def check(self, root):
        # Never read from the queue. Write, rename, unmount, overflow, and
        # descriptor errors all invalidate this case, including after fork.
        poller = select.poll()
        poller.register(self.fd, select.POLLIN)
        if (root != self.root or self._identity() != self.device_inode or poller.poll(0)
                or any(not os.path.samestat(path.stat(), original)
                       for path, original in self.linked_files.items())):
            raise RuntimeError("vLLM source changed during case startup")

    def close(self):
        os.close(self.fd)


def watch_release(root: Path, *, linked_files=False):
    """Decline sharing if the tree cannot be completely watched."""
    if sys.platform != "linux":
        return None
    fd = -1
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if fd < 0:
            return None
        watch = ReleaseWatch(root, fd)
        # MODIFY | ATTRIB | CLOSE_WRITE | MOVED_FROM/TO | CREATE | DELETE
        # | DELETE_SELF | MOVE_SELF | DONT_FOLLOW
        changes = 0x002 | 0x004 | 0x008 | 0x040 | 0x080 | 0x100 | 0x200 | 0x400 | 0x800 | 0x02000000
        stack = [root]
        while stack:
            path = stack.pop()
            if libc.inotify_add_watch(fd, os.fsencode(path), changes) < 0:
                return None
            if path.is_symlink():
                # Editable SDKs link compiled extensions into the source tree.
                # Watch the link *and* its file, and recheck the target inode.
                # Never follow a directory link or accept a dangling link.
                if not linked_files or not path.is_file():
                    return None
                watch.linked_files[path] = path.stat()
                if libc.inotify_add_watch(fd, os.fsencode(path.resolve(strict=True)), changes) < 0:
                    return None
            elif path.is_dir():
                stack.extend(path.iterdir())
            elif not path.is_file():
                return None
        watch.check(root)
        fd = -1
        return watch
    except (AttributeError, OSError):
        return None
    finally:
        if fd >= 0:
            os.close(fd)

