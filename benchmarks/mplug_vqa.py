"""The question-answering judge of DPG-Bench: mPLUG large, VQA (damo/mplug_visual-question-answering_coco_large_en), loaded
from a local copy through modelscope's model code. Same preprocessing and beam search as modelscope's pipeline, which the
official DPG-Bench script calls one question at a time; here the questions of one picture go through in batches."""
import os

import torch
from PIL import Image

MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


class MPlugVQA:
    def __init__(self, model_dir, device="cuda", batch=16):
        from torchvision import transforms
        from transformers import BertTokenizer
        from modelscope.models.multi_modal.mplug import CONFIG_NAME, MPlugConfig
        from modelscope.models.multi_modal.mplug import modeling_mplug
        from modelscope.models.multi_modal.mplug.modeling_mplug import MPlugForVisualQuestionAnswering
        # modelscope's BERT classes were written for transformers 4: with 5 their weight initialisation walks into weight
        # tying that these classes never set up. The weights come from the checkpoint; plain initialisation is enough.
        modeling_mplug.BertPreTrainedModel.init_weights = lambda self: self.apply(self._init_weights)
        config = MPlugConfig.from_yaml_file(os.path.join(model_dir, CONFIG_NAME))
        config.model_dir = model_dir
        net = MPlugForVisualQuestionAnswering(config)
        ck = torch.load(os.path.join(model_dir, "pytorch_model.bin"), map_location="cpu", weights_only=True)
        ck = ck.get("model", ck)
        ck = ck.get("module", ck)
        msg = net.load_state_dict({k.replace("model.", ""): v for k, v in ck.items()}, strict=False)
        missing = [k for k in msg.missing_keys if not k.endswith("position_ids")]
        assert not missing, f"mPLUG checkpoint lacks {missing[:5]}"
        for name in [n for n, _ in net.named_children() if n.endswith("_m")]:      # the training-time momentum copies
            delattr(net, name)
        self.net, self.dev, self.batch = net.to(device).eval(), device, batch
        self.tok = BertTokenizer.from_pretrained(model_dir)
        self.tf = transforms.Compose([transforms.Resize((config.image_res, config.image_res), interpolation=Image.BICUBIC),
                                      transforms.ToTensor(), transforms.Normalize(mean=MEAN, std=STD)])

    @torch.no_grad()
    def __call__(self, image, questions):
        """one picture, a list of questions -> a list of answers"""
        net = self.net
        x = self.tf(image.convert("RGB"))[None].to(self.dev)
        # MPlugForVisualQuestionAnswering.forward(train=False), with the picture encoded once for all its questions
        emb = net.visual_encoder.visual(x.to(dtype=next(net.parameters()).dtype), skip_last_layer=True)
        if net.large:
            emb = net.dropout(net.visn_layer_norm(net.visn_fc(emb)))
        out = []
        for b in range(0, len(questions), self.batch):
            qs = [q.lower() for q in questions[b:b + self.batch]]
            q = self.tok(qs, padding="max_length", truncation=True, max_length=25, return_tensors="pt").to(self.dev)
            e = emb.expand(len(qs), -1, -1)
            atts = torch.ones(e.size()[:-1], dtype=torch.long, device=self.dev)
            text = net.text_encoder(q.input_ids, attention_mask=q.attention_mask, return_dict=True).last_hidden_state
            image_out, question_out = net.fusion_encoder(encoder_embeds=text, attention_mask=q.attention_mask, encoder_hidden_states=e,
                                                         encoder_attention_mask=atts, return_dict=False)
            ids, _ = net.generation(torch.cat([image_out, question_out], 1), torch.cat([atts, q.attention_mask], 1))
            out += [self.tok.decode(i[0], skip_special_tokens=True) for i in ids]
        return out
