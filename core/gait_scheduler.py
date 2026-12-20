import numpy as np

from core.ground_contact import ContactModel
from core.fsm import QuadrupedContactFSM, ContactState

LEGS = ["FL", "FR", "RL", "RR"]

# input s_hat, s_phi(fixed), t_cbar, t_c
# output s_phi

class GaitScheduler:
    def __init__(self, contactmodel, data):
        self.cm = contactmodel
        
        self.t = data.time
        self.t0 =  0 # start of current state, need to update 
        self.phi = self.cm.get_current_phase(self.t)[0]


        self.t_cbar = self.cm.T * (1 - self.cm.THRESHOLD) # fixed swing duration
        self.t_c = self.cm.T * self.cm.THRESHOLD  # fixed stance duration

        self.fsm = QuadrupedContactFSM(self.t_cbar, self.t_c, self.t0)

        th, T = self.cm.THRESHOLD, self.cm.T              # ← 여기서 소비
        for i, name in enumerate(LEGS):
            leg = self.fsm.legs[name]
            if self.phi[i] < th:
                leg.state, leg.t_0 = ContactState.CONTACT, self.t - self.phi[i] * T
            else:
                leg.state, leg.t_0 = ContactState.SWING, self.t - (self.phi[i] - th) * T

    def gait_scheduler(self, s_hat, t): # s_hat is p_foot_contact(0 or 1)
        contact = self.fsm.update(s_hat, t)
        state = self.fsm.legs

        return contact, state



    





        



        