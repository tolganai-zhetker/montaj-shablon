"""«Ауадағы жазу»: камера қозғалады, жазу бөлмедегі орнында тұрады. montaj.py өзі шақырады."""
import cv2, numpy as np


def track(gray, free, a, at):
    """a-кадрдан әр кадрға гомография. free — адам жоқ жер (255)."""
    n = len(gray); Hs = [None] * n; Hs[a] = np.eye(3); lost = 0
    h, w = gray[a].shape; near = np.zeros_like(free[a]); cx, cy = int(at[0]), int(at[1])
    near[max(0, cy - h // 3):cy + h // 3, max(0, cx - w // 2):cx + w // 2] = 255
    def detect(g, m, k=500):
        p = cv2.goodFeaturesToTrack(g, k, 0.01, 7, mask=m)
        return np.zeros((0, 1, 2), np.float32) if p is None else p.astype(np.float32)
    for step, end in ((1, n - 1), (-1, 0)):
        cur = detect(gray[a], cv2.bitwise_and(near, free[a]))
        if len(cur) < 60: cur = detect(gray[a], free[a])
        anc, prev = cur.copy(), np.eye(3)
        for i in range(a + step, end + step, step):
            if len(cur) >= 4:
                p, s1, _ = cv2.calcOpticalFlowPyrLK(gray[i - step], gray[i], cur, None, winSize=(21, 21), maxLevel=3)
                q, s2, _ = cv2.calcOpticalFlowPyrLK(gray[i], gray[i - step], p, None, winSize=(21, 21), maxLevel=3)
                ok = (s1[:, 0] == 1) & (s2[:, 0] == 1) & (np.linalg.norm((q - cur)[:, 0], axis=1) < 1.0)
                xy = np.clip(p[:, 0].round().astype(int), 0, [w - 1, h - 1]); ok &= free[i][xy[:, 1], xy[:, 0]] > 0
                cur, anc = p[ok], anc[ok]
            H = None
            if len(cur) >= 10:
                H, inl = cv2.findHomography(anc, cur, cv2.RANSAC, 2.5)
                if H is not None and (inl[:, 0] == 1).sum() >= 10: k = inl[:, 0] == 1; cur, anc = cur[k], anc[k]
            if H is None: H = prev; lost += 1
            Hs[i] = prev = H
            if len(cur) < 150:                          # жаңа нүктелер қосылады
                m = free[i].copy()
                for p in cur[:, 0]: cv2.circle(m, (int(p[0]), int(p[1])), 8, 0, -1)
                new = detect(gray[i], m, 300)
                if len(new): cur = np.concatenate([cur, new]); anc = np.concatenate([anc, cv2.perspectiveTransform(new, np.linalg.inv(H)).astype(np.float32)])
    return Hs, lost


def smooth(Hs, box, k=2):
    c = [cv2.perspectiveTransform(box[None], H)[0] for H in Hs]
    return [cv2.getPerspectiveTransform(box, np.mean(c[max(0, i - k):i + k + 1], axis=0).astype(np.float32)) for i in range(len(Hs))]
