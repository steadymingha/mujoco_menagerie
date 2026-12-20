"""debug only: QuadrupedContactFSM 사용 예제.

ContactModel 의 phase(phi) + 접촉 추정(s_hat) -> FSM -> QP 에 넘길 stance 벡터.
FSM 은 절대시간으로 돌아간다. 각 다리의 ContactFSM 이 t_0 (현재 phase 가 시작된
시각) 를 스스로 들고 있고, s_phi 가 뒤집힐 때마다 갱신한다. 그래서 호출하는 쪽은
sim.data.time 을 그대로 넘기면 되고, phi 는 시작할 때 seed 하는 데만 쓴다.

실행: 프로젝트 루트에서  ./.venv/bin/python dbug/fsm_demo.py
"""
import sys
import numpy as np
sys.path.insert(0, ".")
from core.ground_contact import ContactModel
from core.fsm import QuadrupedContactFSM, ContactState

LEGS = QuadrupedContactFSM.LEG_NAMES


def make_fsm(cm, t):
    """스케줄에 맞춰 FSM 을 만들고 각 다리를 현재 phase 로 seed 한다.

    seed 없이 두면 네 다리 모두 SWING / t_0 = 0 에서 출발하는데, trot 스케줄상
    t = 0 에는 네 발 다 stance 이고 FL / RR 은 stance 를 이미 75% 지나 있다.
    """
    T, th = cm.T, cm.THRESHOLD
    fsm = QuadrupedContactFSM(t_c_bar=(1 - th) * T, t_c=th * T, t_0=0.0)

    phi, _ = cm.get_current_phase(t)
    for i, name in enumerate(LEGS):
        leg = fsm.legs[name]
        if phi[i] < th:
            leg.state, leg.t_0 = ContactState.CONTACT, t - phi[i] * T
        else:
            leg.state, leg.t_0 = ContactState.SWING, t - (phi[i] - th) * T
    return fsm


def fake_s_hat(phi, t, th):
    """접촉 추정값 대신 쓰는 가짜 센서.
    기본은 스케줄과 동일, 단 FL 은 일찍 닿고(Early) RR 은 늦게 닿는다(Late)."""
    s = np.where(phi < th, 1, 0)
    if 2.0 < t < 4.0 and phi[LEGS.index("FL")] > th + 0.15:
        s[LEGS.index("FL")] = 1      # swing 후반에 미리 착지
    if 4.0 < t < 6.0 and phi[LEGS.index("RR")] < 0.15:
        s[LEGS.index("RR")] = 0      # stance 시작인데 아직 못 닿음
    return s


def main():
    cm = ContactModel()
    T, th, dt = cm.T, cm.THRESHOLD, 0.002
    fsm = make_fsm(cm, 0.0)

    print(f"T={T}  THRESHOLD={th}  stance={th * T:.3f}s  swing={(1 - th) * T:.3f}s")
    print(f"{'t':>6} {'leg':>4} {'phi':>5} {'s_hat':>5}  {'state':<8} {'s_phi':>5} {'t_0':>7}")
    print("-" * 50)

    prev = {name: fsm.legs[name].state.name for name in LEGS}
    for k in range(int(7.0 / dt)):
        t = k * dt
        phi, _ = cm.get_current_phase(t)
        s_vec = fake_s_hat(phi, t, th)

        contact = fsm.update(s_vec, t)

        for i, name in enumerate(LEGS):   # 상태가 바뀐 순간만 출력
            state = fsm.legs[name].state.name
            if state != prev[name]:
                print(f"{t:6.3f} {name:>4} {phi[i]:5.2f} {s_vec[i]:>5}  "
                      f"{state:<8} {contact[i]:>5} {fsm.legs[name].t_0:7.3f}")
                prev[name] = state

    print(f"\ncontact vector for QP (FL,FR,RL,RR) = {contact}")


if __name__ == "__main__":
    main()
