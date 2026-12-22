from math import dist, isfinite

class PrecontactEdgeWitness:
    """Remember measured rear-edge corridor staging without candidate-point leakage.

    Evaluates whether the open gripper staged cleanly behind the support panel's
    unobstructed rear vertical edge for the active target/revision, revoking if
    preparation is lost, blocked, or the panel moves away before entry.
    """
    def __init__(self, panel_move_tolerance_m=0.015):
        self.panel_move_tolerance = float(panel_move_tolerance_m)
        if not isfinite(self.panel_move_tolerance) or self.panel_move_tolerance <= 0:
            raise ValueError('Edge precontact witness requires positive panel motion tolerance')
        self.reset('initial')

    def reset(self, reason='revoked'):
        self.target_key = None
        self.witness_pinch_panel_m = None
        self.witness_panel_position_m = None
        self.witness_time = None
        self.record = dict(reached=False, observed_at_s=None,
                           entry_start_authorized=False, reset_reason=reason,
                           mode='rear_edge_corridor')

    def update(self, *, target_key, edge_measurement, preparation_permitted,
               entry_permitted, blocked, time_s):
        if (target_key is None or edge_measurement is None or
                not preparation_permitted or blocked):
            self.reset('blocked' if blocked else 'no_current_preparation')
            return False
        panel_pos = tuple(map(float, edge_measurement['panel_position_m']))
        pinch_local = tuple(map(float, edge_measurement['pinch_panel_m']))
        if (len(panel_pos) != 3 or len(pinch_local) != 3 or
                not all(isfinite(v) for v in (*panel_pos, *pinch_local, time_s))):
            raise ValueError('Edge precontact measurement must be finite metres and time')
        if target_key != self.target_key:
            self.reset('target_changed')
        if (self.witness_panel_position_m is not None and
                dist(panel_pos, self.witness_panel_position_m) >= self.panel_move_tolerance):
            self.reset('panel_moved_before_entry')
        self.target_key = target_key
        if edge_measurement['in_precontact_corridor']:
            self.witness_pinch_panel_m = pinch_local
            self.witness_panel_position_m = panel_pos
            self.witness_time = float(time_s)
        authorized = bool(entry_permitted and self.witness_panel_position_m is not None)
        self.record = dict(
            mode='rear_edge_corridor',
            reached=self.witness_panel_position_m is not None,
            observed_at_s=self.witness_time,
            observed_pinch_panel_m=self.witness_pinch_panel_m,
            current_pinch_panel_m=pinch_local,
            current_y_behind_rear_edge_m=float(edge_measurement['y_behind_rear_edge_m']),
            current_orientation_error_deg=float(edge_measurement['orientation_error_deg']),
            in_precontact_corridor=bool(edge_measurement['in_precontact_corridor']),
            in_straddle_corridor=bool(edge_measurement['in_straddle_corridor']),
            panel_move_tolerance_m=self.panel_move_tolerance,
            target_key=target_key,
            entry_permission=bool(entry_permitted),
            entry_start_authorized=authorized)
        return authorized
