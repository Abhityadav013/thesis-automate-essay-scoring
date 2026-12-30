import hashlib, json, os, time
from huggingface_hub import HfApi, hf_hub_download
repo, rev = "microsoft/deberta-v3-base", "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"
info = HfApi().model_info(repo, revision=rev, files_metadata=True)
meta = {s.rfilename: s for s in info.siblings}["pytorch_model.bin"]
published = meta.lfs.sha256 if meta.lfs else None
print("repo revision:", info.sha, "| published size:", meta.size, "| published LFS sha256:", published)
d = "data/models/microsoft__deberta-v3-base"
t0 = time.time()
p = hf_hub_download(repo, "pytorch_model.bin", revision=rev, local_dir=d)
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
print("downloaded", p, os.path.getsize(p), "bytes in %.1fs" % (time.time() - t0))
print("local sha256 :", h)
print("matches published:", h == published)
assert h == published and os.path.getsize(p) == meta.size
# config.json already pinned in data/tokenizers; copy next to the weights for from_pretrained
import shutil
shutil.copy("data/tokenizers/microsoft__deberta-v3-base/config.json", d + "/config.json")
json.dump({"repo": repo, "revision": rev, "file": "pytorch_model.bin", "bytes": os.path.getsize(p), "sha256": h, "published_lfs_sha256": published,
           "match": h == published, "config_json_sha256": hashlib.sha256(open(d + "/config.json", "rb").read()).hexdigest(),
           "note": "pickle file; loaded only with weights_only=True; no other weight source"}, open("data/models/weights_provenance.json", "w"), indent=2)
