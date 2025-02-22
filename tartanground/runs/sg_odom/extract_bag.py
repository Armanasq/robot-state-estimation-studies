"""Dump /state_estimator/anymal_state (400 Hz) and tf frame info of the TartanGround ANYmal ROS1 bag to npz/json.
usage: extract_bag.py <P2000.bag> <out_dir>"""
import sys, json, numpy as np
from pathlib import Path
from rosbags.highlevel import AnyReader
bag, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
T, P, Q, VL, VA, JP, JV, JE, CS, CW, CP = ([] for _ in range(11))
with AnyReader([bag]) as r:
    cs = [c for c in r.connections if c.topic == '/state_estimator/anymal_state']
    jn = cn = None
    for con, t, raw in r.messages(connections=cs):
        m = r.deserialize(raw, con.msgtype)
        if jn is None:
            jn = list(m.joints.name); cn = [c.name for c in m.contacts]
        T.append((t * 1e-9, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9))
        p = m.pose.pose; P.append([p.position.x, p.position.y, p.position.z]); Q.append([p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w])
        v = m.twist.twist; VL.append([v.linear.x, v.linear.y, v.linear.z]); VA.append([v.angular.x, v.angular.y, v.angular.z])
        JP.append(m.joints.position); JV.append(m.joints.velocity); JE.append(m.joints.effort)
        CS.append([c.state for c in m.contacts]); CW.append([[c.wrench.force.x, c.wrench.force.y, c.wrench.force.z] for c in m.contacts])
        CP.append([[c.position.x, c.position.y, c.position.z] for c in m.contacts])
    frames = {}
    for con, t, raw in r.messages(connections=[c for c in r.connections if c.topic == '/tf_static']):
        for tr in r.deserialize(raw, con.msgtype).transforms:
            tt = tr.transform
            frames[tr.child_frame_id] = dict(parent=tr.header.frame_id, t=[tt.translation.x, tt.translation.y, tt.translation.z], q=[tt.rotation.x, tt.rotation.y, tt.rotation.z, tt.rotation.w])
    tf_pairs = set()
    for con, t, raw in r.messages(connections=[c for c in r.connections if c.topic == '/tf']):
        for tr in r.deserialize(raw, con.msgtype).transforms:
            tf_pairs.add((tr.header.frame_id, tr.child_frame_id))
T = np.array(T)
np.savez_compressed(out / 'bag_state.npz', t_bag=T[:, 0], t_stamp=T[:, 1], pos=np.array(P), quat_xyzw=np.array(Q), v_lin_base=np.array(VL), v_ang_base=np.array(VA),
                    joint_pos=np.array(JP), joint_vel=np.array(JV), joint_effort=np.array(JE), contact_state=np.array(CS), contact_wrench=np.array(CW), contact_pos_odom=np.array(CP))
json.dump(dict(joint_names=jn, contact_names=cn, tf_static=frames, tf_dynamic_pairs=sorted(tf_pairs)), open(out / 'bag_frames.json', 'w'), indent=1)
print(len(T), jn, cn, len(frames), len(tf_pairs))
