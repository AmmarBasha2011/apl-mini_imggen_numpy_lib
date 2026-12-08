"""مولّد تلقائياً — مكتبة mini_imggen_numpy_lib لـ APL.

مكتبة mini_imggen_numpy_lib للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية mini_imggen_numpy_lib، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

MINI_IMGGEN_NUMPY_LIB_FUNCS = {
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_AR_بيجرام_نص": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.ARBigramText",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_AR_بيجرام_نص_بريديكت_التالي": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.ARBigramText.predict_next",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_AR_بيجرام_نص_جينيرات": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.ARBigramText.generate",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_AR_بيجرام_نص_حمّل": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.ARBigramText.load",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_AR_بيجرام_نص_ريلو": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.ARBigramText.relu",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_AR_بيجرام_نص_زيرو_جرادس": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.ARBigramText.zero_grads",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_AR_بيجرام_نص_ساف": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.ARBigramText.save",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_AR_بيجرام_نص_سجد_ستيب": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.ARBigramText.sgd_step",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_AR_بيجرام_نص_سوفتماكس": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.ARBigramText.softmax",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_AR_بيجرام_نص_فوروارد": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.ARBigramText.forward",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_AR_بيجرام_نص_لوس_اند_جرادس": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.ARBigramText.loss_and_grads",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_AR_بيجرام_نص_نص_يمبيد": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.ARBigramText.text_embed",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_AR_بيجرام_نص_ينيت_توكين_فروم_نص": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.ARBigramText.init_token_from_text",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_إعداد": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.Config",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_بويلد_داتاسيت": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.build_dataset",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_ترين_موديل": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.train_model",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_ترين_نص_موديل": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.train_text_model",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_توكينس_إلى_يماج": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.tokens_to_image",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_توكينيز_نص": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.tokenize_text",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_جينيرات_نص_فروم_موديل": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.generate_text_from_model",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_جينيرات_يماج_فروم_موديل": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.generate_image_from_model",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_حمّل_اند_بريبروسيس_يماج": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.load_and_preprocess_image",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_حمّل_نص_داتاسيت": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.load_text_dataset",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_ضبط_سيد": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.set_seed",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_لاونتش_جراديو": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.launch_gradio",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_ماك_باتشيس": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.make_batches",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_ماك_نص_باتشيس": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.make_text_batches",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_نص_فوكاب": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.TextVocab",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_نص_فوكاب_بويلد": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.TextVocab.build",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_نص_فوكاب_حمّل": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.TextVocab.load",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_نص_فوكاب_ديكود": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.TextVocab.decode",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_نص_فوكاب_ساف": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.TextVocab.save",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_نص_فوكاب_ينكود": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.TextVocab.encode",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_يماج_إلى_توكينس": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.image_to_tokens",
}

MINI_IMGGEN_NUMPY_LIB_CONSTS = {
    "ميني_يمجين_نومبي_ليب_TOKEN_VOCAB_SIZE": "mini_imggen_numpy_lib.TOKEN_VOCAB_SIZE",
    "ميني_يمجين_نومبي_ليب_ميني_يمجين_نومبي_ليب_TOKEN_VOCAB_SIZE": "mini_imggen_numpy_lib.mini_imggen_numpy_lib.TOKEN_VOCAB_SIZE",
}

IMPORT_MODULES = ['mini_imggen_numpy_lib', 'mini_imggen_numpy_lib.mini_imggen_numpy_lib']
IMPORT_CHECK = r"(?<![\w.])(?:mini_imggen_numpy_lib)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

MINI_IMGGEN_NUMPY_LIB_HELP = [
    "# mini_imggen_numpy_lib - مكتبة mini_imggen_numpy_lib للغة APL",
]

_MINI_IMGGEN_NUMPY_LIB_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _mini_imggen_numpy_lib_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in MINI_IMGGEN_NUMPY_LIB_CONSTS:
        return MINI_IMGGEN_NUMPY_LIB_CONSTS[word]
    if word in MINI_IMGGEN_NUMPY_LIB_FUNCS:
        return MINI_IMGGEN_NUMPY_LIB_FUNCS[word] + (open_paren or "")
    return match.group(0)


def MINI_IMGGEN_NUMPY_LIB_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _MINI_IMGGEN_NUMPY_LIB_TOKEN.sub(_mini_imggen_numpy_lib_replace, text)
