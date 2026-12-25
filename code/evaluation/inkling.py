from importlib.util import find_spec
from pathlib import Path


def capture_after_layer(text):
    def replace(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError(f"Unexpected native source at {old[:55]}")
        text = text.replace(old, new)

    for visit in ("i", "coda_first_visit + offset"):
        old = f"            self._capture(captures, {visit}, state)\n            layer(state, positions, forward_batch)"

        old = "\n" + old
        replace(
            old,
            f"\n            layer(state, positions, forward_batch)\n            self._capture(captures, {visit}, state)",
        )
    replace("                self._capture(captures, first_visit + offset, state)\n", "")
    replace(
        "                    messages=messages,\n                )\n        coda_first_visit",
        "                    messages=messages,\n                )\n                self._capture(captures, first_visit + offset, state)\n        coda_first_visit",
    )
    replace(
        "            captures.append(hidden.to(self.lm_head.weight.dtype))\n            return hidden, captures.finalize()\n        return hidden",
        "            return hidden, captures.finalize()\n        return hidden",
    )
    replace(
        "    def set_dspark_layers_to_capture(",
        "    def set_dflash_layers_to_capture(self, layer_ids):\n"
        "        if list(layer_ids) != [1, 12, 23, 34, 45] or self.llm.config.num_layer_visits != 48:\n"
        "            raise ValueError('Inkling draft training taps mismatch')\n"
        "        self.llm.layers_to_capture = list(layer_ids)\n\n    def set_dspark_layers_to_capture(",
    )
    compile(text, "inkling2.py", "exec")
    return text


def install(folder):
    module = find_spec("sglang")
    if module is None or not module.origin:
        raise ImportError("Install the Inkling-compatible SGLang build")
    original = Path(module.origin).parent / "srt/models/inkling2.py"
    source = original.read_text(encoding="utf-8")
    patched = capture_after_layer(source)
    (folder / "patched").mkdir(exist_ok=True)
    (folder / "patched/inkling2.py").write_text(patched, encoding="utf-8")
