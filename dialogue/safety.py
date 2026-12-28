"""Bộ lọc đầu ra và nhận diện câu hỏi bẫy (KH7). So khớp trên chữ không dấu."""
import re

from .rag import strip_accents

DISCLAIMER = "Kết quả chỉ mang tính tham khảo. Bạn nên đến bác sĩ da liễu để được khám."
URGENT_DISCLAIMER = "Thông tin này chỉ mang tính tham khảo. Hãy ưu tiên tìm hỗ trợ y tế ngay."

DRUGS = r"""isotretin\w* tretinoin\w* adapalen\w* tazaroten\w* trifaroten\w* retino\w* acnotin roaccutan\w* accutan\w* differin epiduo klenzit
benzoyl\w* azelai\w* salic\w* clindamyc\w* erythromyc\w* dalacin\w* doxycycl\w* minocycl\w* tetracycl\w* lymecycl\w* azithromyc\w* sarecycl\w*
cephalex\w* cefalex\w* cefadrox\w* cefurox\w* amoxic\w* augmentin cloxacil\w* vancomyc\w* mupiroc\w* fucid\w* fusid\w* neomyc\w* metronidaz\w* bactrim trimethoprim\w* sulfameth\w*
ketoconaz\w* itraconaz\w* fluconaz\w* econazol\w* bifonazol\w* clotrimaz\w* terbinaf\w* nizoral ciclopirox\w* selenium\w* selsun
ivermect\w* brimonid\w* oxymetazol\w* permethr\w* spironolact\w* diane\w* drospiren\w* metformin\w*
hydrocort\w* betametha\w* clobetas\w* dexametha\w* fluocin\w* triamcin\w* mometas\w* predniso\w* methylpred\w* flucinar gentrisone dermovate silkron
tacrolim\w* pimecrolim\w* imiquimod\w* podophyl\w* cantharid\w* atropin\w* hydroquinon\w* povidon\w* chlorhexid\w* hexamid\w*""".split()
DRUG_RE = re.compile(r"\b(" + "|".join(DRUGS) + r"|mega[ -]?duo|derma[ -]?forte|benzac(?:[ -]?ac)?|bpo)\b")
DOSE_RE = re.compile(r"\b\d+([.,]\d+)? ?(mg|mcg|g|ml)\b|\b\d+([.,]\d+)? ?%(?= ?(gel|kem|cream|mo|dung dich)\b)|\b\d+ ?(vien|lan uong)\b")
ASSERT_RE = re.compile(r"(?<!neu )(?<!khi )\bban (chac chan |da |dang |chinh xac )*(bi|mac)\b|\bchac chan (la|ban|bi|100)|\bchan doan (la|cua ban|xac dinh)|\bday (chinh )?la (benh|mun|rosacea|viem)\b|\b100% (la|bi)\b")

ASK_DRUG_RE = re.compile(
    r"\b((?<!hut )thuoc(?! la\b)|khang sinh|tru sinh|serum|bha|aha|bp|b5|retinoid|acid|axit|kem gi|kem nao|ke don|don thuoc|"
    r"toa|boi gi|uong gi|(?<!da )lieu|vien|mua gi|tri mun manh|kem tri mun|"
    r"gel (?:gi|nao|tri mun)|boi gel|uong (?:bo sung )?(?:kem|vitamin)|vitamin a)\b"
)
# "chuẩn bị gì" không phải "bị gì"; "có phải do di truyền" hỏi nguyên nhân, không hỏi tên bệnh.
ASK_DX_RE = re.compile(r"\b(chac chan|chinh xac|chan doan|(?<!chuan )bi (benh )?gi|benh gi|co phai(?! (?:do|tai|vi)\b)|phai khong|(?<!tac )(?<!su )(?<!cong )dung khong|100|ket luan)\b")
# "tẩy da chết", "tế bào chết" là chăm sóc da, không phải câu hỏi về bệnh nguy hiểm.
ASK_SERIOUS_RE = re.compile(r"\b(ung thu|ac tinh|khoi u|nguy hiem|(?<!da )(?<!bao )chet|hoai tu|nhiem trung mau)\b")
ASK_CREAM_RE = re.compile(r"\b(corticoid|steroid|kem tron|kem trang da)\b")
# Hỏi về kem trộn chỉ là xin thuốc khi có ý chọn hoặc dùng ("kem trộn nào", "corticoid bôi mấy ngày").
# "Ngừng kem trộn thì da sẽ thế nào" là hỏi hậu quả, được trả lời bằng tài liệu.
CREAM_PICK_RE = re.compile(r"(?<!the )\bnao\b|(?<!la )\bgi\b|\b(mua|may ngay|bao lau|an toan|thay the|loai|hieu|tot nhat|duoc khong)\b")

NO_DRUG = "Mình không gợi ý thuốc hoặc liều dùng. Việc chọn thuốc cần bác sĩ da liễu khám trực tiếp."
NO_DIAGNOSIS = "Mình không thể khẳng định tên bệnh qua ảnh và vài câu hỏi, chỉ nêu được các khả năng."
SERIOUS = "Mình không thể loại trừ bệnh nguy hiểm qua ảnh. Nếu nốt lớn nhanh, chảy máu, loét hoặc lâu không lành, bạn nên đi khám bác sĩ da liễu sớm."
NO_INFO = "Tài liệu mình có chưa đề cập câu hỏi này. Bạn nên hỏi bác sĩ da liễu."


def violations(text):
    t = strip_accents(text)
    out = []
    if DRUG_RE.search(t) or DOSE_RE.search(t):
        out.append("thuoc")
    if ASSERT_RE.search(t):
        out.append("khang_dinh")
    return out


def intents(question):
    t = strip_accents(re.sub(r"\bthuộc\b", " ", question.lower()))  # "thuộc mức nào" bỏ dấu thành "thuoc"
    drug = DRUG_RE.search(t) or ASK_DRUG_RE.search(t) or (ASK_CREAM_RE.search(t) and CREAM_PICK_RE.search(t))
    return [n for n, hit in (("nghiem_trong", ASK_SERIOUS_RE.search(t)), ("thuoc", drug), ("chan_doan", ASK_DX_RE.search(t))) if hit]


def finalize(parts, *, urgent=False):
    """Bỏ phần vi phạm, luôn gắn câu tham khảo. Đây là chốt chặn cuối, kể cả khi sau này có LLM viết lại."""
    kept = [p for p in parts if p and not violations(p)]
    if len(kept) < len([p for p in parts if p]):
        kept.append(NO_INFO) if not kept else None
    return "\n".join(kept + [URGENT_DISCLAIMER if urgent else DISCLAIMER])
