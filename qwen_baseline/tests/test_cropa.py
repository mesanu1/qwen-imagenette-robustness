"""CPU checks for CroPA. No model weights, real prompts from the dataset or Slurm jobs."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from PIL import Image
import torch

import attacks
import runner
import summary
from test_pipeline import Batch, Toy, make_plan


class Tokenizer:
    all_special_ids = [7, 56, 57, 58, 59]

    def convert_tokens_to_ids(self, token):
        assert token == "<|im_end|>"
        return 7

    def __call__(self, text, **kwargs):
        # Keep words separate from the chat markers (IDs 5 to 9).
        return SimpleNamespace(input_ids=torch.tensor([[12 + len(w) for w in text.split()]]))


class Processor:
    tokenizer = Tokenizer()

    def apply_chat_template(self, messages, **kwargs):
        system = messages[0]["content"] if messages[0]["role"] == "system" else ""
        return system + "|" + messages[-1]["content"][-1]["text"]

    def __call__(self, text, images, do_rescale, **kwargs):
        x = attacks.pixels(images[0], "cpu") if do_rescale else images[0]
        system, question = text[0].split("|", 1)
        system = self.tokenizer(system).input_ids[0].tolist()
        question = self.tokenizer(question).input_ids[0].tolist()
        # System, role, image, question, end of turn, assistant.
        ids = [5] + system + [7, 8, 56, 58, 58, 58, 58, 57] + question + [7, 9]
        return Batch(input_ids=torch.tensor([ids]), pixel_values=x)

    def decode(self, tokens, **kwargs):
        return "tench" if tokens[0] == 10 else "gas pump"


class Model(Toy):
    config = SimpleNamespace(vision_end_token_id=57)

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(64, 4)
        torch.nn.init.zeros_(self.embedding.weight)
        self.offsets = []
        self.generated = []
        self.answers = []

    def get_input_embeddings(self):
        return self.embedding

    def generate(self, input_ids, pixel_values, **kwargs):
        self.generated.append(pixel_values.clone())
        start = input_ids[0].tolist().index(57) + 1
        reply = 10 if input_ids[0, start] == 15 else 11
        if start == 11:  # A two-word system instruction reverses the clean answer.
            reply = 21 - reply
        return torch.cat([input_ids, torch.tensor([[reply, 7]])], dim=1)

    def forward(self, input_ids, labels, pixel_values, **kwargs):
        start = (input_ids[0] == 9).nonzero()[0].item() + 1
        assert (labels[:, :start] == -100).all()
        assert torch.equal(input_ids[:, start:], labels[:, start:])
        self.answers.append(labels[0, start:].tolist())
        embeddings = self.embedding(input_ids)
        self.offsets.append(embeddings.detach().clone())
        # Both gradients are positive, so the opposite updates are easy to check.
        return SimpleNamespace(loss=1 + pixel_values.mean() + embeddings.mean())


class CroPATests(unittest.TestCase):
    def setUp(self):
        self.img = Image.new("RGB", (3, 4), (128, 127, 254))
        self.clean = attacks.pixels(self.img, "cpu")
        self.proc = Processor()
        self.questions = ["one", "next question"]

    def test_opposite_directions_and_separate_prompts(self):
        for method, direction in [(attacks.targeted_cropa, -1), (attacks.untargeted_cropa, 1)]:
            model = Model()
            images, trace = method(model, self.proc, self.img, 10, 1/255, 4/255, "gas pump",
                                   prompts=self.questions, prompt_interval=2, prompt_step_size=0.01,
                                   checkpoints=[1, 10], seed=0)
            counts = [0, 0]
            for t, values in zip(trace, model.offsets):
                i = t["prompt_index"]
                expected = torch.zeros_like(values)
                expected[:, 9:10+i] = -direction * 0.01 * counts[i]
                torch.testing.assert_close(values, expected)
                self.assertEqual(t["prompt_updated"], t["step"] % 2 == 0)
                counts[i] += t["prompt_updated"]
            self.assertTrue(all(counts))
            for k, y in images.items():
                torch.testing.assert_close(y, (self.clean + direction * min(k, 4)/255).clamp(0, 1))
                self.assertFalse(y.requires_grad)
            self.assertFalse(model.generated)
            self.assertFalse(model.embedding._forward_hooks)
            self.assertEqual(model.embedding.weight.count_nonzero(), 0)
            self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_clean_answers_and_seed(self):
        model = Model()
        params = dict(steps=6, step_size=1/255, epsilon=4/255, seed=4,
                      prompts=self.questions, checkpoints=[6], prompt_interval=1)
        images, trace = attacks.untargeted_cropa(model, self.proc, self.img, **params)
        self.assertEqual(len(model.generated), 2)
        self.assertTrue(all(t["system_prompt_index"] is None for t in trace))
        self.assertTrue(all(torch.equal(x, self.clean) for x in model.generated))
        self.assertEqual({(r["prompt_index"], r["reference"]) for r in trace},
                         {(0, "tench"), (1, "gas pump")})
        self.assertEqual(model.answers, [[10 + r["prompt_index"]] for r in trace])
        other, repeat = attacks.untargeted_cropa(model, self.proc, self.img, **params)
        self.assertEqual(trace, repeat)
        self.assertTrue(torch.equal(images[6], other[6]))

    def test_system_pairs_share_question_offsets(self):
        params = dict(steps=12, step_size=1/255, epsilon=4/255, seed=4, checkpoints=[12],
                      prompts=self.questions, prompt_interval=1, prompt_step_size=0.01)
        _, baseline = attacks.untargeted_cropa(Model(), self.proc, self.img, **params)
        for targeted in [False, True]:
            model = Model()
            params["system_prompts"] = ["brief", "answer differently"]
            if targeted:
                _, trace = attacks.targeted_cropa(model, self.proc, self.img, target="tench", **params)
            else:
                _, trace = attacks.untargeted_cropa(model, self.proc, self.img, **params)
            pairs = [(t["prompt_index"], t["system_prompt_index"]) for t in trace]
            self.assertEqual(set(pairs), {(0, 0), (0, 1), (1, 0), (1, 1)})
            self.assertEqual([i for i, j in pairs], [t["prompt_index"] for t in baseline])
            self.assertEqual(len(model.generated), 0 if targeted else 4)
            self.assertTrue(all(torch.equal(x, self.clean) for x in model.generated))
            counts = [0, 0]
            for (i, j), values, answer in zip(pairs, model.offsets, model.answers):
                # The system shifts the question's position. Only its words get updated.
                start = 10 + j
                expected = torch.zeros_like(values)
                expected[:, start:start+1+i] = counts[i] * (0.01 if targeted else -0.01)
                torch.testing.assert_close(values, expected)
                self.assertEqual(answer, [17] if targeted else [10 if i == j else 11])
                counts[i] += 1

    def test_system_options(self):
        args = Model(), self.proc, self.img, 3, 1/255, 4/255
        params = dict(prompts=self.questions, checkpoints=[3])
        _, old = attacks.untargeted_cropa(*args, system_prompt="brief", **params)
        _, new = attacks.untargeted_cropa(*args, system_prompts=["brief"], **params)
        self.assertEqual(old, new)
        for invalid in [[], "brief", [" "], [1]]:
            with self.assertRaises(ValueError):
                attacks.untargeted_cropa(*args, system_prompts=invalid, **params)
        with self.assertRaises(ValueError):
            attacks.untargeted_cropa(*args, system_prompt="a", system_prompts=["b"], **params)

    def test_hook_removed_on_error(self):
        model = Model()
        def fail(**kwargs):
            raise RuntimeError("test failure")
        model.forward = fail
        with self.assertRaisesRegex(RuntimeError, "test failure"):
            attacks.targeted_cropa(model, self.proc, self.img, 1, 1/255, 4/255, "church",
                                    prompts=self.questions)
        self.assertFalse(model.embedding._forward_hooks)

    def test_recipe(self):
        with self.assertRaises(ValueError):
            make_plan("small_cropa", classification_prompt=True)
        with self.assertRaises(ValueError):
            make_plan("small_cropa", image_only=True)
        plan = make_plan("small_cropa", pilot=True)
        with self.assertRaises(ValueError):
            make_plan("small_cropa", system_prompt=plan["evaluation_prompt"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"test.png"
            self.img.save(path)
            plan["images"][0].update(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            (root/"plan.json").write_text(json.dumps(plan))
            runner.run_shard(Model(), self.proc, plan, root, root, 0)
            saved = json.loads((root/"shard0/0.json").read_text())
            self.assertTrue(saved["records"][0]["trace"][0]["prompt_updated"])
            assert all(t["reference"] == "church" for t in saved["records"][1]["trace"])
            self.assertIn("gas pump", {t["reference"] for t in saved["records"][0]["trace"]})
            contexts = (root/"shard0/attack_context_0.txt").read_text()
            self.assertNotIn(plan["evaluation_prompt"], contexts)
            params = plan["cases"][0]["params"]
            for system in params["system_prompts"]:
                for prompt in params["prompts"]:
                    self.assertIn(system + "|" + prompt, contexts)
            self.assertEqual((root/"shard0/evaluation_context.txt").read_text(), "|" + plan["evaluation_prompt"])
            summary.summarize(root)
            self.assertIn("5 questions, 3 system prompts", (root/"report.md").read_text())
