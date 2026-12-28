from hashlib import sha256


def state_digest(sim):
    digest = sha256()

    def add(*args):
        digest.update(repr(args).encode())

    for cid, c in sim.cells.items():
        plane = c.backend._control_plane
        for rep in getattr(plane, "replicas", [c.backend]):
            ctl = rep._control_plane._connection.control
            assert not ctl.scheduler.requests and not ctl.pending
            add(
                cid,
                ctl.index,
                ctl.version,
                sorted(ctl.highwater.items()),
                sorted(ctl.ready_hashes.items()),
            )
            for block in ctl.pool.blocks:
                if block.block_hash is not None or block.ref_cnt:
                    add(block.block_id, block.block_hash, block.ref_cnt)
        for uid, x in sorted(c._progress.items()):
            add(uid, *(getattr(v, "ticks", v) for v in x.values()))
    return digest.hexdigest()
