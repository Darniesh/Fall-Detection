
import os, re
import numpy as np
from torch.utils.data import Dataset

NTU_LABEL_MAP = {
    "A001": 0, "A002": 0, "A003": 0, "A004": 0,
    "A005": 0, "A006": 0, "A014": 0, "A015": 0,
    "A016": 0, "A017": 0, "A018": 0, "A019": 0,
    "A020": 0, "A021": 0, "A022": 0, "A023": 0,
    "A028": 0, "A029": 0, "A049": 0, "A050": 0,
    "A051": 0, "A052": 0, "A053": 0, "A054": 0,
    "A055": 0, "A059": 0, "A060": 0,
    "A007": 1, "A008": 1, "A009": 1, "A013": 1,
    "A024": 1, "A025": 1, "A026": 1, "A027": 1,
    "A030": 1, "A031": 1, "A032": 1, "A033": 1,
    "A034": 1, "A035": 1, "A036": 1, "A039": 1,
    "A040": 1, "A056": 1, "A057": 1, "A058": 1,
    "A038": 2, "A043": 2, "A044": 2, "A045": 2,
    "A046": 2, "A047": 2, "A048": 2,
    "A010": 3, "A011": 3, "A012": 3, "A037": 3,
    "A041": 3, "A042": 3,
}

def _extract_action_code(filepath):
    name = os.path.splitext(os.path.basename(filepath))[0].upper()
    match = re.search(r'A(\d{3})', name)
    return f"A{match.group(1)}" if match else "UNKNOWN"

def parse_skeleton_file(filepath, max_frames=300, num_joints=25):
    frames = []
    try:
        with open(filepath, 'r') as f:
            lines = f.read().split()
        idx = 0
        num_frames = int(lines[idx]); idx += 1
        for _ in range(num_frames):
            num_bodies = int(lines[idx]); idx += 1
            joints = np.zeros((num_joints, 3), dtype=np.float32)
            for b in range(num_bodies):
                idx += 10
                n_joints = int(lines[idx]); idx += 1
                for j in range(n_joints):
                    x, y, z = float(lines[idx]), float(lines[idx+1]), float(lines[idx+2])
                    if b == 0 and j < num_joints:
                        joints[j] = [x, y, z]
                    idx += 12
                if b == 0:
                    break
            frames.append(joints)
            if len(frames) >= max_frames:
                break
    except Exception:
        return None
    if not frames:
        return None
    arr = np.stack(frames)
    if len(arr) < max_frames:
        pad = np.zeros((max_frames - len(arr), num_joints, 3), dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=0)
    return arr[:max_frames]

class NTUSkeletonDataset(Dataset):
    def __init__(self, skeleton_dir, label_map=None, max_frames=300):
        self.label_map = label_map or NTU_LABEL_MAP
        self.max_frames = max_frames
        all_files = [
            os.path.join(skeleton_dir, f)
            for f in os.listdir(skeleton_dir)
            if f.endswith('.skeleton')
        ]
        self.files = [f for f in all_files
                      if _extract_action_code(f) in self.label_map]
        print(f"  NTUSkeletonDataset: {len(self.files)} valid files loaded")

    @staticmethod
    def _extract_action_code(filepath):
        return _extract_action_code(filepath)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fp = self.files[idx]
        data = parse_skeleton_file(fp, self.max_frames)
        label = self.label_map[_extract_action_code(fp)]
        if data is None:
            data = np.zeros((self.max_frames, 25, 3), dtype=np.float32)
        return data, label

class URFallDataset(Dataset):
    def __init__(self, ur_dir, max_frames=300):
        self.max_frames = max_frames
        self.samples = []
        for folder in sorted(os.listdir(ur_dir)):
            fpath = os.path.join(ur_dir, folder)
            if not os.path.isdir(fpath):
                continue
            label = 1 if folder.startswith('fall') else 0
            frames = sorted([
                os.path.join(fpath, f)
                for f in os.listdir(fpath)
                if f.endswith(('.png', '.jpg', '.jpeg'))
            ])
            if frames:
                self.samples.append((frames, label))
        print(f"  URFallDataset: {len(self.samples)} sequences loaded")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        frames, label = self.samples[idx]
        return frames[:self.max_frames], label
