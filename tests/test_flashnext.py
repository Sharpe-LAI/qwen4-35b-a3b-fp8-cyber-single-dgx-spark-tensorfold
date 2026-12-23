"""Profile selection and source provenance without Docker or model weights."""
import os
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "dcb30798b53d3b49da5f5bf829f9460ad80c9dcc"


def run(*args, **changes):
    env = dict(PATH=os.environ["PATH"], HOME="/tmp", DRY_RUN="1",
               MODEL_CONFIG="/dev/null", TENSORFOLD_API_KEY="test-secret")
    env.update(changes)
    return subprocess.check_output(args, cwd=ROOT, env=env, text=True)


class FlashNextTests(unittest.TestCase):
    def test_default(self):
        cmd = run("./start.sh")
        for value in ("flashnext-v1-3d0b1b5-sm121", "TF_FLASHNEXT_DENSE_FP8=1",
                      "TF_FLASHNEXT_DECODE_GRAPH=1", "--backend cuda --kv-cache fp8",
                      "TF_FLASHNEXT_MOE_DECODE_FP8=1", ":/huggingface:ro",
                      "serve /huggingface/hub/models--sharpe-nl", "-e TENSORFOLD_API_KEY "):
            self.assertIn(value, cmd)
        for value in ("test-secret", "--drafter", "--no-drafts", "TF_FLASHNEXT_KV_PAGES="):
            self.assertNotIn(value, cmd)

    def test_optional_drafter(self):
        cmd = run("./start.sh", DRAFTS="dflash2", PARALLEL="4")
        self.assertIn("TF_FLASHNEXT_KV_PAGES=256", cmd)
        self.assertIn("TF_FLASHNEXT_DECODE_GRAPH=0", cmd)
        self.assertIn("--drafter /huggingface/", cmd)
        self.assertIn("--no-drafts", run("./start.sh", DRAFTS="0"))

    def test_fallback(self):
        cmd = run("./start.sh", TF_REF=UPSTREAM)
        self.assertIn("main-dcb3079-sm121", cmd)
        self.assertIn("serve /root/.cache/huggingface/", cmd)
        self.assertNotIn("TF_FLASHNEXT_", cmd)
        self.assertEqual(run("bash", "-c", 'source scripts/config.sh; echo "$engine_dockerfile"',
                             TF_REF=UPSTREAM).strip(), "Dockerfile.upstream")

    def test_build_inputs(self):
        recipe = (ROOT / "Dockerfile").read_text()
        self.assertIn("git apply --check", recipe)
        self.assertNotIn("github.com/MiaAI-Lab", recipe)
        self.assertIn(run("bash", "-c", 'source scripts/config.sh; echo "$TF_REF"').strip(), recipe)
        patch = (ROOT / "patches/flashnext.patch").read_text()
        files = [line for line in patch.splitlines() if line.startswith("diff --git ")]
        self.assertGreater(len(files), 0)
        self.assertTrue(all(line.startswith("diff --git a/zig/") for line in files))
        self.assertEqual(len(files), patch.count("+// TensorFold changes by MiaAI-Lab"))
        for owner in ("miaai", "tensorfold"):
            for name in ("NOTICE", "LICENSE"):
                self.assertTrue((ROOT / "licenses" / owner / name).is_file())

    def test_profile_label_required(self):
        cmd = """
        source scripts/config.sh
        docker() {
            case "$*" in
                *tf.ref*) echo "$TF_REF" ;;
                *tf.sm*) echo "$TF_SM" ;;
                *tf.profile*) echo "$label" ;;
            esac
        }
        label=other
        if image_matches_config; then exit 1; fi
        label=flashnext-v1
        image_matches_config
        """
        run("bash", "-c", cmd)
