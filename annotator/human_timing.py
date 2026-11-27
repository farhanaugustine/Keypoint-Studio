"""GUI observation time, not a claim of cognitive effort. Monotonic, resume-safe event records."""
import time

class HumanTimer:
    def __init__(self,session,idle_seconds=60,clock=time.monotonic):
        self.session=session;self.clock=clock;self.idle=idle_seconds
        self.last=clock();self.last_input=self.last;self.frame=session.current
        self.focused=True;self.visits={};self.values={};self.dirty=True
        self._visit(self.frame)
    def _visit(self,frame):
        self.visits[frame]=self.visits.get(frame,0)+1
        self.values.setdefault(frame,dict(elapsed_seconds=0.,active_seconds=0.,idle_seconds=0.,unfocused_seconds=0.,interactions=0,saves=0))
    def update(self,focused=None):
        now=self.clock();dt=max(0,now-self.last);v=self.values[self.frame]
        v['elapsed_seconds']+=dt
        if self.focused:
            active=max(0,min(now,self.last_input+self.idle)-self.last)
            v['active_seconds']+=active;v['idle_seconds']+=dt-active
        else:v['unfocused_seconds']+=dt
        self.last=now
        if self.frame!=self.session.current:
            self.snapshot('leave');self.frame=self.session.current;self._visit(self.frame);self.last_input=now
        if focused is not None:self.focused=focused
    def touch(self,event=None):
        self.update();self.last_input=self.clock();self.values[self.frame]['interactions']+=1
    def snapshot(self,reason):
        self.session.log('human_time',dict(frame=self.frame,reason=reason,visits=self.visits[self.frame],
            idle_threshold_seconds=self.idle,**self.values[self.frame]))
    def saved(self):
        self.update();self.values[self.frame]['saves']+=1;self.snapshot('approved_save')
    def close(self):
        self.update();self.snapshot('close')
