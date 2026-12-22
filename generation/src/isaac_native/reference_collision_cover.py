import json
from pathlib import Path
import numpy as np
from .planning import rotation_wxyz

ROOT=Path(__file__).resolve().parents[2]


_CLUSTER_CACHE={}


def _use_clustered_gripper_spheres(fixture):
    return bool(fixture and fixture.get('manufacturer_asset')
                and not fixture.get('stage2_gripped_tool')
                and 'workshop023' not in str(fixture.get('id', '')))


def _cluster_subset(centers, radii, max_spheres, start_pitch=0.010):
    if len(centers) <= max_spheres:
        return [dict(center=c.tolist(), radius=float(r)) for c, r in zip(centers, radii)], 0.
    pitch = float(start_pitch)
    while True:
        idx = np.floor(centers / pitch).astype(int)
        groups = {}
        for i, key in enumerate(map(tuple, idx)):
            groups.setdefault(key, []).append(i)
        if len(groups) <= max_spheres:
            break
        pitch *= 1.08
    out = []
    for g in sorted(groups.values(), key=lambda ids: ids[0]):
        c_sub = centers[g]
        r_sub = radii[g]
        c_mid = 0.5 * (c_sub.min(0) + c_sub.max(0))
        rad = float(np.max(np.linalg.norm(c_sub - c_mid, axis=1) + r_sub))
        out.append(dict(center=c_mid.tolist(), radius=rad))
    return out, float(pitch)


def _prune_dominated_spheres(centers, radii):
    order = np.argsort(-radii)
    c_ord = centers[order]
    r_ord = radii[order]
    keep = []
    for idx in range(len(order)):
        if keep:
            d = np.linalg.norm(c_ord[keep] - c_ord[idx], axis=1)
            if np.any(d + r_ord[idx] <= r_ord[keep] + 1e-7):
                continue
        keep.append(idx)
    return c_ord[keep], r_ord[keep]


def _minimax_cluster_subset(centers, radii, max_spheres, protect_mask=None, *,
                            max_abs_y=None, max_abs_x=None, min_inner_y=None, cap_z=None,
                            distal_max_abs_y=None):
    n = len(centers)
    if n <= max_spheres:
        return [dict(center=c.tolist(), radius=float(r)) for c, r in zip(centers, radii)], 0.
    members = [[i] for i in range(n)]
    cur_c = centers.copy()
    cur_r = radii.copy()
    min_raw_r = radii.copy()
    active = np.ones(n, dtype=bool)
    pen = np.zeros(n, dtype=float)
    if protect_mask is not None:
        pen[np.asarray(protect_mask, dtype=bool)] = .0035

    def _hull_penalty(cmid, rp):
        extra = 0.
        if max_abs_y is not None:
            extra = extra + np.maximum(0., (np.abs(cmid[..., 1]) + rp) - float(max_abs_y))
        if distal_max_abs_y is not None:
            extra = extra + np.where(
                cmid[..., 2] >= 0.118,
                np.maximum(0., (np.abs(cmid[..., 1]) + rp) - float(distal_max_abs_y)),
                0.,
            )
        if max_abs_x is not None:
            extra = extra + np.maximum(0., (np.abs(cmid[..., 0]) + rp) - float(max_abs_x))
        if min_inner_y is not None:
            extra = extra + np.where(
                (cmid[..., 2] + rp >= 0.1025) & (np.abs(cmid[..., 1]) >= 0.025),
                np.maximum(0., float(min_inner_y) - (np.abs(cmid[..., 1]) - rp)),
                0.,
            )
        if cap_z is not None:
            extra = extra + 8.0 * np.maximum(0., (cmid[..., 2] + rp) - float(cap_z))
        return 8.0 * extra

    dist = np.linalg.norm(cur_c[:, None, :] - cur_c[None, :, :], axis=2)
    r_pair = np.maximum(.5 * (dist + cur_r[:, None] + cur_r[None, :]),
                        np.maximum(cur_r[:, None], cur_r[None, :]))
    cmid0 = .5 * (cur_c[:, None, :] + cur_c[None, :, :])
    cost = ((r_pair - np.minimum(min_raw_r[:, None], min_raw_r[None, :]))
            + np.maximum(pen[:, None], pen[None, :])
            + _hull_penalty(cmid0, r_pair))
    np.fill_diagonal(cost, np.inf)
    n_active = n
    max_bulge = 0.
    while n_active > max_spheres:
        i, j = divmod(int(np.argmin(cost)), n)
        if i == j or not active[i] or not active[j]:
            break
        mem = members[i] + members[j]
        c_sub = centers[mem]
        r_sub = radii[mem]
        c_new = .5 * ((c_sub - r_sub[:, None]).min(0) + (c_sub + r_sub[:, None]).max(0))
        for step in range(10):
            vals = np.linalg.norm(c_sub - c_new, axis=1) + r_sub
            k = int(np.argmax(vals))
            vec = c_sub[k] - c_new
            vn = float(np.linalg.norm(vec))
            if vn > 1e-9:
                c_new = c_new + (.25 / (step + 1)) * (vals[k] - vals.mean()) * (vec / vn)
        rad_new = float(np.max(np.linalg.norm(c_sub - c_new, axis=1) + r_sub))
        mr = float(r_sub.min())
        max_bulge = max(max_bulge, rad_new - mr)
        members[i] = mem
        cur_c[i] = c_new
        cur_r[i] = rad_new
        min_raw_r[i] = mr
        pen[i] = max(pen[i], pen[j])
        active[j] = False
        cost[j, :] = np.inf
        cost[:, j] = np.inf
        act_idx = np.flatnonzero(active)
        act_idx = act_idx[act_idx != i]
        if len(act_idx):
            d_i = np.linalg.norm(cur_c[act_idx] - c_new, axis=1)
            rp = np.maximum(.5 * (d_i + rad_new + cur_r[act_idx]), np.maximum(rad_new, cur_r[act_idx]))
            c_i = ((rp - np.minimum(mr, min_raw_r[act_idx]))
                   + np.maximum(pen[i], pen[act_idx])
                   + _hull_penalty(.5 * (cur_c[act_idx] + c_new), rp))
            cost[i, act_idx] = c_i
            cost[act_idx, i] = c_i
        cost[i, i] = np.inf
        n_active -= 1
    out = [dict(center=cur_c[k].tolist(), radius=float(cur_r[k])) for k in np.flatnonzero(active)]
    return out, float(max_bulge)


def cluster_gripper_spheres(raw_spheres, max_spheres, *, legacy=False):
    if max_spheres < 1:
        raise ValueError('Gripper collision sphere budget must be positive')
    if len(raw_spheres) <= max_spheres:
        out = [dict(center=[float(x) for x in s['center']], radius=float(s['radius'])) for s in raw_spheres]
        return out, dict(clustered=False, pitch_m=0., raw_count=len(raw_spheres), output_count=len(out))
    cache_key = (
        'v22',
        bool(legacy),
        len(raw_spheres),
        int(max_spheres),
        tuple(round(float(x), 6) for x in raw_spheres[0]['center']),
        round(float(raw_spheres[0]['radius']), 6),
        tuple(round(float(x), 6) for x in raw_spheres[-1]['center']),
        round(float(raw_spheres[-1]['radius']), 6),
    )
    cached = _CLUSTER_CACHE.get(cache_key)
    if cached is not None:
        return [dict(center=list(s['center']), radius=float(s['radius'])) for s in cached[0]], dict(cached[1])
    centers = np.asarray([s['center'] for s in raw_spheres], dtype=float)
    radii = np.asarray([s['radius'] for s in raw_spheres], dtype=float)
    if legacy:
        tip_mask = (
            (centers[:, 2] >= 0.105)
            & (np.abs(centers[:, 1]) <= 0.075)
            & (np.abs(centers[:, 0]) <= 0.032)
        )
        mid_mask = (
            (~tip_mask)
            & (centers[:, 2] >= 0.060)
            & (np.abs(centers[:, 1]) <= 0.090)
            & (np.abs(centers[:, 0]) <= 0.048)
        )
        proximal_mask = ~(tip_mask | mid_mask)
        proximal_budget_min = min(64, max(24, max_spheres // 12))
        mid_budget_min = min(256, max(96, max_spheres // 3))
        tip_budget = max(1, max_spheres - mid_budget_min - proximal_budget_min)
        tip_out, tip_pitch = _cluster_subset(
            centers[tip_mask], radii[tip_mask], tip_budget, start_pitch=0.003
        )
        mid_budget = max(1, max_spheres - len(tip_out) - proximal_budget_min)
        mid_out, mid_pitch = _cluster_subset(
            centers[mid_mask], radii[mid_mask], mid_budget, start_pitch=0.005
        )
        proximal_budget = max(1, max_spheres - len(tip_out) - len(mid_out))
        proximal_out, proximal_pitch = _cluster_subset(
            centers[proximal_mask], radii[proximal_mask], proximal_budget, start_pitch=0.010
        )
        out = tip_out + mid_out + proximal_out
        info = dict(
            clustered=True,
            pitch_m=float(proximal_pitch),
            tip_pitch_m=float(tip_pitch),
            distal_pitch_m=float(mid_pitch),
            tip_count=len(tip_out),
            distal_count=len(mid_out),
            proximal_count=len(proximal_out),
            raw_count=len(raw_spheres),
            output_count=len(out),
        )
        _CLUSTER_CACHE[cache_key] = (out, info)
        return [dict(center=list(s['center']), radius=float(s['radius'])) for s in out], dict(info)
    c_nd, r_nd = _prune_dominated_spheres(centers, radii)
    raw_max_y = float(np.max(np.abs(c_nd[:, 1]) + r_nd))
    raw_max_x = float(np.max(np.abs(c_nd[:, 0]) + r_nd))
    dist_y_mask = c_nd[:, 2] >= 0.118
    raw_dist_max_y = float(np.max(np.abs(c_nd[dist_y_mask, 1]) + r_nd[dist_y_mask])) if np.any(dist_y_mask) else raw_max_y
    saddle_mask = (c_nd[:, 2] + r_nd >= 0.1045) & (c_nd[:, 2] < 0.110) & (np.abs(c_nd[:, 1]) <= 0.043)
    raw_sad_z = float(np.max(c_nd[saddle_mask, 2] + r_nd[saddle_mask])) if np.any(saddle_mask) else 0.11195
    inner_jaw = (~saddle_mask) & (c_nd[:, 2] + r_nd >= 0.100) & (np.abs(c_nd[:, 1]) >= 0.026) & (np.abs(c_nd[:, 1]) - r_nd <= 0.045)
    subsaddle_mask = (~saddle_mask) & (~inner_jaw) & (c_nd[:, 2] >= 0.082) & (c_nd[:, 2] < 0.110) & (np.abs(c_nd[:, 1]) <= 0.043)
    tip_crest = (~saddle_mask) & (~subsaddle_mask) & (~inner_jaw) & (c_nd[:, 2] + r_nd >= 0.1485)
    outer_crest = (~saddle_mask) & (~subsaddle_mask) & (~inner_jaw) & (~tip_crest) & (
        ((np.abs(c_nd[:, 1]) + r_nd >= 0.0755) & (c_nd[:, 2] >= 0.065))
        | ((np.abs(c_nd[:, 1]) + r_nd >= 0.0645) & (c_nd[:, 2] >= 0.120))
    )
    x_crest = (~saddle_mask) & (~subsaddle_mask) & (~inner_jaw) & (~tip_crest) & (~outer_crest) & (np.abs(c_nd[:, 0]) + r_nd >= 0.0365) & (c_nd[:, 2] >= 0.055)
    exact_mask = saddle_mask | inner_jaw | tip_crest | outer_crest | x_crest
    n_exact = int(exact_mask.sum())
    if max_spheres >= n_exact + 6:
        out = [dict(center=c.tolist(), radius=float(r)) for c, r in zip(c_nd[exact_mask], r_nd[exact_mask])]
        rem_mask = ~exact_mask
        rem_palm = rem_mask & (c_nd[:, 2] < 0.106) & (np.abs(c_nd[:, 1]) <= 0.043)
        rem_sub = rem_mask & subsaddle_mask
        rem_ld = rem_mask & (c_nd[:, 2] >= 0.106) & (c_nd[:, 1] < 0.)
        rem_rd = rem_mask & (c_nd[:, 2] >= 0.106) & (c_nd[:, 1] >= 0.)
        rem_lk = rem_mask & (~rem_palm) & (~rem_sub) & (c_nd[:, 2] < 0.106) & (c_nd[:, 1] < 0.)
        rem_rk = rem_mask & (~rem_palm) & (~rem_sub) & (c_nd[:, 2] < 0.106) & (c_nd[:, 1] >= 0.)
        rem_budget = max_spheres - n_exact
        scale_r = float(rem_budget) / 361.
        palm_floor = min(max(1, int(rem_palm.sum())), max(1, min(28, rem_budget // 4)))
        sub_floor = min(max(1, int(rem_sub.sum())), max(1, min(24, rem_budget // 5)))
        b_sub = min(max(1, int(rem_sub.sum())), max(sub_floor, int(round(68 * scale_r))))
        b_palm = min(max(1, int(rem_palm.sum())), max(palm_floor, int(round(68 * scale_r))))
        b_lk = min(max(1, int(rem_lk.sum())), max(1, int(round(72 * scale_r))))
        b_rk = min(max(1, int(rem_rk.sum())), max(1, int(round(72 * scale_r))))
        rem_dist = max(2, rem_budget - b_sub - b_palm - b_lk - b_rk)
        b_ld = max(1, rem_dist // 2)
        b_rd = max(1, rem_dist - b_ld)
        while b_sub + b_palm + b_lk + b_rk + b_ld + b_rd > rem_budget:
            progressed = False
            for key_name, flr in (('lk', 8), ('rk', 8), ('rd', 4), ('ld', 4), ('palm', palm_floor), ('sub', sub_floor)):
                val = locals()['b_' + key_name]
                if val > flr:
                    if key_name == 'lk': b_lk -= 1
                    elif key_name == 'rk': b_rk -= 1
                    elif key_name == 'rd': b_rd -= 1
                    elif key_name == 'ld': b_ld -= 1
                    elif key_name == 'palm': b_palm -= 1
                    elif key_name == 'sub': b_sub -= 1
                    progressed = True
                    break
            if not progressed:
                for key_name in ('lk', 'rk', 'rd', 'ld', 'palm', 'sub'):
                    val = locals()['b_' + key_name]
                    if val > 1:
                        if key_name == 'lk': b_lk -= 1
                        elif key_name == 'rk': b_rk -= 1
                        elif key_name == 'rd': b_rd -= 1
                        elif key_name == 'ld': b_ld -= 1
                        elif key_name == 'palm': b_palm -= 1
                        elif key_name == 'sub': b_sub -= 1
                        progressed = True
                        break
            if not progressed:
                break
        bulges = {'saddle': 0.}
        counts = {'saddle': int(saddle_mask.sum())}
        for mask, bud, key, cz in (
            (rem_sub, b_sub, 'subsaddle', 0.1065),
            (rem_ld, b_ld, 'left_distal', None),
            (rem_rd, b_rd, 'right_distal', None),
            (rem_lk, b_lk, 'left_knuckle', raw_sad_z),
            (rem_rk, b_rk, 'right_knuckle', raw_sad_z),
            (rem_palm, b_palm, 'palm', 0.1050),
        ):
            sub, bulge = _minimax_cluster_subset(
                c_nd[mask], r_nd[mask], bud,
                max_abs_y=raw_max_y, max_abs_x=raw_max_x, min_inner_y=0.0414, cap_z=cz,
                distal_max_abs_y=raw_dist_max_y,
            )
            out.extend(sub)
            bulges[key] = float(bulge)
            counts[key] = len(sub)
        counts['left_distal'] += int(((inner_jaw | tip_crest | outer_crest | x_crest) & (c_nd[:, 2] >= 0.106) & (c_nd[:, 1] < 0.)).sum())
        counts['right_distal'] += int(((inner_jaw | tip_crest | outer_crest | x_crest) & (c_nd[:, 2] >= 0.106) & (c_nd[:, 1] >= 0.)).sum())
        counts['left_knuckle'] += int(((outer_crest | x_crest) & (c_nd[:, 2] < 0.106) & (c_nd[:, 1] < 0.)).sum())
        counts['right_knuckle'] += int(((outer_crest | x_crest) & (c_nd[:, 2] < 0.106) & (c_nd[:, 1] >= 0.)).sum())
    else:
        left_distal = (~saddle_mask) & (~subsaddle_mask) & (c_nd[:, 2] >= 0.106) & (c_nd[:, 1] < 0.)
        right_distal = (~saddle_mask) & (~subsaddle_mask) & (c_nd[:, 2] >= 0.106) & (c_nd[:, 1] >= 0.)
        palm_mask = (~saddle_mask) & (~subsaddle_mask) & (c_nd[:, 2] < 0.106) & (np.abs(c_nd[:, 1]) <= 0.043)
        left_knuckle = (~saddle_mask) & (~subsaddle_mask) & (~palm_mask) & (c_nd[:, 2] < 0.106) & (c_nd[:, 1] < 0.)
        right_knuckle = (~saddle_mask) & (~subsaddle_mask) & (~palm_mask) & (c_nd[:, 2] < 0.106) & (c_nd[:, 1] >= 0.)
        scale_b = float(max_spheres) / 855.
        b_sad = min(max(1, int(saddle_mask.sum())), max(1, int(round(128 * scale_b))))
        b_sub = max(1, int(round(48 * scale_b)))
        b_ld = max(1, int(round(220 * scale_b)))
        b_rd = max(1, int(round(220 * scale_b)))
        b_lk = max(1, int(round(88 * scale_b)))
        b_rk = max(1, int(round(88 * scale_b)))
        b_palm = max(1, max_spheres - b_sad - b_sub - b_ld - b_rd - b_lk - b_rk)
        while b_sad + b_sub + b_ld + b_rd + b_lk + b_rk + b_palm > max_spheres:
            if b_ld >= b_rd and b_ld > 1: b_ld -= 1
            elif b_rd > 1: b_rd -= 1
            elif b_lk >= b_rk and b_lk > 1: b_lk -= 1
            elif b_rk > 1: b_rk -= 1
            elif b_sub > 1: b_sub -= 1
            elif b_sad > 1: b_sad -= 1
            elif b_palm > 1: b_palm -= 1
            else: break
        out = []
        bulges = {}
        counts = {}
        for mask, bud, key in (
            (saddle_mask, b_sad, 'saddle'),
            (subsaddle_mask, b_sub, 'subsaddle'),
            (left_distal, b_ld, 'left_distal'),
            (right_distal, b_rd, 'right_distal'),
            (left_knuckle, b_lk, 'left_knuckle'),
            (right_knuckle, b_rk, 'right_knuckle'),
            (palm_mask, b_palm, 'palm'),
        ):
            cm, rm = c_nd[mask], r_nd[mask]
            sub, bulge = _minimax_cluster_subset(
                cm, rm, bud, max_abs_y=raw_max_y, max_abs_x=raw_max_x, min_inner_y=0.0414,
                distal_max_abs_y=raw_dist_max_y,
            )
            out.extend(sub)
            bulges[key] = float(bulge)
            counts[key] = len(sub)
    info = dict(
        clustered=True,
        pitch_m=float(bulges['palm']),
        saddle_pitch_m=float(bulges['saddle']),
        tip_pitch_m=float(max(bulges['left_distal'], bulges['right_distal'])),
        distal_pitch_m=float(max(bulges['left_knuckle'], bulges['right_knuckle'])),
        tip_count=counts['left_distal'] + counts['right_distal'] + counts['saddle'],
        distal_count=counts['left_knuckle'] + counts['right_knuckle'] + counts['subsaddle'],
        proximal_count=counts['palm'],
        raw_count=len(raw_spheres),
        output_count=len(out),
    )
    _CLUSTER_CACHE[cache_key] = (out, info)
    return [dict(center=list(s['center']), radius=float(s['radius'])) for s in out], dict(info)


def tool_bounds(fixture):
    bounds=[]
    if fixture.get('manufacturer_asset'):
        from .robot_grippers import gripper_collision_spheres
        gripper_collision_spheres(fixture)  # Load the complete retained manufacturer coverage.
        if not _use_clustered_gripper_spheres(fixture):
            coverage=json.loads((ROOT/fixture['manufacturer_asset']['collision_spheres']).read_text())
            for mesh in coverage['meshes']:
                # At the original20mm interior grasp, the inner fingers and
                # distal knuckles also border the boxes. Split their ORIGINAL
                # bounds at tool-local Z90mm; refine the complete distal volume.
                # The proximal plus distal boxes exactly cover the original box.
                # Budget growth still retains every part/cell and all margins.
                low=np.asarray(mesh['min_m'],dtype=float);high=np.asarray(mesh['max_m'],dtype=float)
                distal=high[2]>.09 and '/base_link/' not in mesh['path']
                if distal and low[2]<.09:
                    proximal_high=high.copy();proximal_high[2]=.09
                    bounds.append(dict(link='tool0',name=mesh['path']+':proximal',low=low.tolist(),
                        high=proximal_high.tolist(),spacing=.025,margin=0.))
                    low=low.copy();low[2]=.09
                bounds.append(dict(link='tool0',name=mesh['path']+(':distal' if distal else ''),
                    low=low.tolist(),high=high.tolist(),spacing=.004 if distal else .025,margin=0.))
            if fixture.get('stage2_gripped_tool'):
                bounds.append(dict(link='tool0',name='finger_closing_sweep',low=[-.019,-.080,.040],
                    high=[.019,.080,.150],spacing=.025,margin=0.))
    for part in fixture['parts']:
        size=np.asarray(part['size_m'],dtype=float);center=np.asarray(part['position_m'],dtype=float)
        # Match upstream's nominal part bounds. Held-tool translation and
        # rotation limits remain native runtime guards, not sphere inflation.
        margin=0.
        bounds.append(dict(link='tool0',name=part['name'],low=(-size/2).tolist(),high=(size/2).tolist(),
            translation=center.tolist(),orientation_wxyz=part.get('orientation_wxyz',[1.,0.,0.,0.]),
            spacing=.025,margin=float(margin)))
    return bounds


def tile_cover(fixed,bounds,fixture=None):
    fixed_count=sum(len(v) for v in fixed.values());scale=1.
    use_clustered=_use_clustered_gripper_spheres(fixture)
    arm_budget=256 if use_clustered else 1024
    for item in bounds:
        low=np.asarray(item['low']);high=np.asarray(item['high'])
        if not np.isfinite([low,high]).all() or np.any(high<low):raise ValueError('Invalid collision cover bounds')
    def counts(item):
        return np.maximum(1,np.ceil((np.asarray(item['high'])-item['low'])/(item['spacing']*scale)).astype(int))
    if fixed_count+len(bounds)>=arm_budget:raise ValueError('Too many distinct bounded parts for reference cover')
    while fixed_count+sum(int(np.prod(counts(item))) for item in bounds)>=arm_budget:
        scale*=1.1
    spheres={k:list(v) for k,v in fixed.items()};parts=[]
    for item in bounds:
        low=np.asarray(item['low']);high=np.asarray(item['high']);n=counts(item);cell=(high-low)/n
        radius=max(.001,float(np.linalg.norm(cell)/2))+item['margin']
        rotation=rotation_wxyz(item.get('orientation_wxyz',[1.,0.,0.,0.]))
        translation=np.asarray(item.get('translation',[0.,0.,0.]))
        start=len(spheres.get(item['link'],[]))
        for grid in np.ndindex(*n):
            center=rotation.apply(low+(np.asarray(grid)+.5)*cell)+translation
            spheres.setdefault(item['link'],[]).append(dict(center=center.tolist(),radius=radius))
        parts.append(dict(item,counts=n.tolist(),sphere_radius_m=radius,
            cell_half_diagonal_m=float(np.linalg.norm(cell)/2),full_box_covered=True,
            link_sphere_start=start,link_sphere_count=int(np.prod(n))))
    gripper_cluster_info=None
    if use_clustered:
        from .robot_grippers import gripper_collision_spheres
        raw_gripper=gripper_collision_spheres(fixture)
        current_total=sum(len(v) for v in spheres.values())
        legacy_cluster=('maintenance043' in str((fixture or {}).get('id','')))
        max_gripper=min(760,980-current_total) if legacy_cluster else min(855,985-current_total)
        clustered,gripper_cluster_info=cluster_gripper_spheres(raw_gripper,max_spheres=max_gripper,legacy=legacy_cluster)
        start=len(spheres.get('tool0',[]))
        spheres.setdefault('tool0',[]).extend(clustered)
        parts.append(dict(link='tool0',name='clustered_gripper_spheres',
            link_sphere_start=start,link_sphere_count=len(clustered),**gripper_cluster_info))
    total=sum(len(v) for v in spheres.values())
    if total>=1024:raise RuntimeError('Reference collision sphere budget exceeded')
    return spheres,dict(method='Pinned extrinsic-dexterity export_robot per-part tiled AABB algorithm',
        spacing_scale=scale,total_spheres=total,fixed_spheres=fixed_count,parts=parts,
        gripper_cluster_info=gripper_cluster_info,
        native_geometry_changed=False,coverage='Every original part bound or retained manufacturer sphere is enclosed completely')
