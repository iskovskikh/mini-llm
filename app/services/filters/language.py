import logging

import fasttext

from settings.base import BASE_DIR

logger = logging.getLogger(__name__)

model = fasttext.load_model(str(BASE_DIR / "models" / "lid.176.ftz"))

"""
List of supported languages

af als am an ar arz as ast av az azb ba bar bcl be bg bh bn bo bpy br bs bxr ca cbk ce ceb ckb co cs cv 
cy da de diq dsb dty dv el eml en eo es et eu fa fi fr frr fy ga gd gl gn gom gu gv he hi hif hr hsb ht 
hu hy ia id ie ilo io is it ja jbo jv ka kk km kn ko krc ku kv kw ky la lb lez li lmo lo lrc lt lv mai mg 
mhr min mk ml mn mr mrj ms mt mwl my myv mzn nah nap nds ne new nl nn no oc or os pa pam pfl pl pms pnb ps 
pt qu rm ro ru rue sa sah sc scn sco sd sh si sk sl so sq sr su sv sw ta te tg th tk tl tr tt tyv ug uk ur 
uz vec vep vi vls vo wa war wuu xal xmf yi yo yue zh

"""


def is_valid_language(text: str, allowed_lags: list[str]) -> bool:
    clean = text[:1000].replace("\n", " ")
    (label,), (score,) = model.predict(clean)
    result = label in [f"__label__{lang}" for lang in allowed_lags]
    logger.debug(f"{label} ({score}) {result=}")

    return result
