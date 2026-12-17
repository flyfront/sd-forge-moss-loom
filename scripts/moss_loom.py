import os
from pathlib import Path

import gradio as gr
from lib_moss_loom.hook import is_moss, wrap_method
from lib_moss_loom.prompt import extract
from lib_moss_loom.tables import Tables

from modules import scripts
from modules.paths_internal import models_path

TABLES = Tables(Path(models_path) / "moss_loom", "MOSS Loom Prefix")
INFO_OFF = "MOSS Loom auto negative"


def _describe(entry) -> str:
    notes = [f"K={entry.vectors}"] if entry.vectors > 1 else []
    if entry.variant in ("base", "sft"):
        notes.append(entry.variant)
    return f"`@{entry.name}`" + (f" ({', '.join(notes)})" if notes else "")


def _available() -> str:
    entries = sorted(TABLES.refresh().values(), key=lambda e: e.name.lower())
    if not entries:
        return f"No dictionary found in `{TABLES.directory}`"
    shown = ", ".join(_describe(entry) for entry in entries[:40])
    return f"{len(entries)} available: {shown}{' …' if len(entries) > 40 else ''}"


class MossLoomPrefix(scripts.Script):
    sorting_priority = 18140  # after NegPiP (18139)

    def title(self):
        return "MOSS Loom Prefix"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        with gr.Accordion("MOSS Loom Prefix", open=False):
            gr.Markdown("Write `@keyword` in the prompt to use a MOSS Loom dictionary (MOSS-Image only).")
            auto_negative = gr.Checkbox(
                True,
                label="Add the same @keyword to the negative prompt",
                info="Without it CFG also amplifies the style: stronger colors and highlights. Nothing is added when the negative prompt already has one.",
            )
            names = gr.Markdown(_available())
            gr.Button("Rescan", size="sm").click(_available, outputs=[names], show_progress="hidden")

        self.infotext_fields = [(auto_negative, lambda d: d.get(INFO_OFF) != "False")]
        return [auto_negative]

    def process(self, p, auto_negative: bool = True, *args, **kwargs):
        if not is_moss(p.sd_model):
            return  # `@name` is ordinary text for every other model
        entries = TABLES.refresh()
        if not entries:
            return

        used, weights = {}, []
        for pos_name, neg_name in (("all_prompts", "all_negative_prompts"), ("all_hr_prompts", "all_hr_negative_prompts")):
            positives, negatives = getattr(p, pos_name, None), getattr(p, neg_name, None)
            if not positives or not negatives or len(positives) != len(negatives):
                continue
            negatives = list(negatives)
            for i, text in enumerate(positives):
                _, keys, w = extract(text, entries)
                _, neg_keys, neg_w = extract(negatives[i], entries)
                if auto_negative and keys and not neg_keys:
                    tags = ", ".join(f"@{entries[k].name}" for k in keys)
                    negatives[i] = f"{tags}, {negatives[i]}" if negatives[i].strip() else tags
                used.update(dict.fromkeys(keys + neg_keys))
                weights += w + neg_w
            setattr(p, neg_name, negatives)
        if not used:
            return

        # a table may have been replaced since the texts were cached
        for name in ("cached_c", "cached_uc", "cached_hr_c", "cached_hr_uc"):
            if hasattr(p, name):
                setattr(p, name, [None, None, None])
        wrap_method(p, "setup_conds", TABLES)
        wrap_method(p, "calculate_hr_conds", TABLES)

        if not auto_negative:
            p.extra_generation_params[INFO_OFF] = "False"
        print("[MOSS Loom Prefix] " + ", ".join(f"@{entries[k].name} ({os.path.basename(entries[k].path)}{f', K={entries[k].vectors}' if entries[k].vectors > 1 else ''})" for k in used))
        if weights:
            print(f"[MOSS Loom Prefix] weights on @names are not supported and were ignored: {', '.join(weights)}")
