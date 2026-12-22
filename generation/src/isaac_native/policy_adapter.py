
class PolicyCommandRejected(RuntimeError):
    """Predicted motion rejected by the unchanged reference collision guard."""
    def __init__(self,time_s,detail,reason='predicted_world_collision',evidence=None):
        super().__init__(detail)
        self.time_s=float(time_s)
        self.reason=reason
        self.evidence=evidence
