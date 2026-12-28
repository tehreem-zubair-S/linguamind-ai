"""
LinguaMind AI - starter dataset builder.

Creates data/linguamind_dataset.csv (about 5,250 rows, 40 seed messages per language x intent) with columns:
    text      : the short message
    language  : english | roman_urdu | mixed
    intent    : greeting | question | request | complaint | thanks
    base_id   : id of the hand-written seed message the row was derived from
                (used for a "grouped" split so the test set contains unseen messages)
    source    : seed_template  (rows made by this script)
                group_collected (rows YOU add by hand -> set this value)

IMPORTANT: this is a STARTER dataset. The seed messages are hand-written, then
varied with neutral prefixes/suffixes, casing, punctuation and letter
elongation. Your group should append real messages (friends, classmates, your
own chats - remove names/numbers) with source = group_collected and re-run
the notebook. See README.md.

Labelling guide
    english     : English words only.
    roman_urdu  : Urdu grammar written in Latin script; only unavoidable loanwords.
    mixed       : code-switching - English and Roman Urdu words in the same message.
"""
import os
import random
import re

import pandas as pd

random.seed(42)

SEEDS = {
    "english": {
        "greeting": [
            "hello", "hi there", "good morning", "good evening", "hey how are you",
            "hi, hope you are doing well", "hello everyone", "good afternoon",
            "hey, what's up", "greetings", "hi, nice to meet you",
            "hello, how is your day going", "good night", "hey buddy",
        ],
        "question": [
            "what time does the meeting start", "where is the nearest bank",
            "how much does this cost", "when will the results be announced",
            "can you tell me who the instructor is", "is the library open",
            "how do i reset my password", "why is the server down",
            "which bus goes to the university", "what is the deadline for submission",
            "do you know the exam date", "how long will the delivery take",
            "is this assignment individual or group", "where can i find the lecture slides",
        ],
        "request": [
            "please send me the notes", "can you share the project file",
            "kindly help me with this assignment", "please call me when you are free",
            "could you lend me your charger", "i need you to review my report",
            "please forward the email to the team", "send me the location please",
            "help me fix this bug", "please extend the deadline",
            "can you pick me up from campus", "please update the attendance sheet",
            "kindly share the lab manual", "please remind me about the quiz",
        ],
        "complaint": [
            "the food was cold and the service was terrible", "my order has not arrived yet",
            "the internet is not working again", "this app keeps crashing and it is very annoying",
            "i am very disappointed with the support team", "the class was cancelled without any notice",
            "you charged me twice for the same item", "the delivery was late and the package was damaged",
            "nobody is replying to my emails", "the wifi in the hostel is extremely slow",
            "this is unacceptable i want a refund", "the lab computers are always broken",
            "the product quality is very poor", "i have been waiting for an hour and no one helped",
        ],
        "thanks": [
            "thank you so much", "thanks a lot for your help", "i really appreciate it",
            "thanks for the quick reply", "thank you for sharing the notes", "much appreciated",
            "thanks, that was very helpful", "thank you for your time", "many thanks for the support",
            "thanks buddy you saved me", "i am grateful for your help", "thank you, it works now",
            "thanks for letting me know", "cheers for the help",
        ],
    },
    "roman_urdu": {
        "greeting": [
            "assalam o alaikum", "salam", "walaikum assalam", "kaise ho", "kya haal hai",
            "subha bakhair", "aap kaise hain", "salam dost kya hal chal hai", "aadab",
            "khairiyat se ho", "shab bakhair", "khush amdeed", "eid mubarak", "sab theek thaak",
        ],
        "question": [
            "yeh kitne ka hai", "aap ka naam kya hai", "imtihan kab shuru hoga",
            "bus kahan se milegi", "aap kahan rehte hain", "kya aaj dukaan khuli hai",
            "yeh kaam kaise hoga", "ghar kab pohanchoge", "kya tum kal aa rahe ho",
            "is ki qeemat kya hai", "kitni der lagegi", "kaun si kitab parhni hai",
            "tumhari tabiyat ab kaisi hai", "paisay kab milenge",
        ],
        "request": [
            "mujhe apne notes bhej do", "meherbani karke mujhe call karna",
            "mujhe thora sa waqt dein", "baraye meherbani darwaza band kar dein",
            "mujhe apni kitab de do", "zara pani dena", "mujhe location bhej do",
            "kal subha mujhe jaga dena", "meherbani karke jaldi aa jao",
            "meri madad karo", "mujhe paisay udhaar chahiye", "mujhe ek cup chai bana do",
            "mujhe wahan tak chor do", "apna number mujhe de dein",
        ],
        "complaint": [
            "khana bohat thanda tha aur service bohat kharab thi", "mera saman abhi tak nahi pohancha",
            "internet phir se band ho gaya hai", "yeh bohat bura tareeqa hai",
            "koi mere sawal ka jawab nahi deta", "maine paisay do dafa diye hain",
            "aap ne mujhe bohat intezar karwaya", "dukandaar ne mujhe ghalat cheez de di",
            "bijli subha se gayab hai", "class bina bataye cancel kar di gayi",
            "mujhe is service se bohat shikayat hai", "yeh cheez bilkul bekar nikli",
            "kharab raste ne pareshan kar diya hai", "kisi ne meri baat nahi suni",
        ],
        "thanks": [
            "bohat shukriya", "aap ka bohat bohat shukriya", "meherbani aap ki", "jazakallah",
            "shukria bhai", "bohat mehrbani aap ne meri madad ki", "allah aap ko khush rakhe shukriya",
            "bohat achi baat shukriya", "aap ka ehsan hai", "shukriya meray dost",
            "bohat shukria jaan", "tahe dil se shukriya", "shukriya aap ka waqt dene ka",
            "mehrbani aap ka tawun",
        ],
    },
    "mixed": {
        "greeting": [
            "hello bhai kaise ho", "hi yaar kya haal hai", "good morning sab ko",
            "assalam o alaikum how are you", "hey dost what's up", "hello sir aap kaise hain",
            "hi everyone salam", "good evening bhai jaan", "hello aap sab ko eid mubarak",
            "hey yaar long time no see kya chal raha hai", "hi subha bakhair have a great day",
            "hello dosto kaise hain aap sab", "salam hope you are doing well", "hi baji kaisi hain aap",
        ],
        "question": [
            "meeting kab start hogi sir", "yaar yeh assignment ki deadline kya hai",
            "kya aap mujhe bata sakte ho what is the fee", "bhai yeh product kitne ka hai",
            "exam ka schedule kab announce hoga", "where is the library yaar mujhe nahi pata",
            "kya lab open hai", "is class ka timing kya hai", "how much time lagega delivery mein",
            "kya aap ko pata hai results kab aayenge", "bhai password reset kaise karte hain",
            "which bus jati hai university tak", "kya project group mein hai ya individual",
            "yeh server down kyun hai",
        ],
        "request": [
            "please mujhe notes send kar do", "bhai zara file share karna",
            "can you mujhe call back karna", "yaar please meri help karo assignment mein",
            "mujhe project ka link send karo please", "please deadline extend kar dein",
            "kindly mujhe location bhej dein", "bhai charger de do for a minute",
            "mujhe report review karwana hai please check kar do",
            "please mujhe quiz ke baare mein remind kar dena",
            "yeh work complete kar dena please", "bhai mujhe ride de do campus tak",
            "please email forward kar dein team ko", "sir please lab manual share kar dein",
        ],
        "complaint": [
            "delivery bohat late hui and package damaged tha", "yaar internet phir se down hai it is so annoying",
            "mera order abhi tak nahi aaya very disappointing", "support team koi reply nahi de rahi",
            "app bar bar crash ho rahi hai", "khana bilkul thanda tha and service was bad",
            "class cancel kar di bina notice ke", "unhone mujhe double charge kar diya refund chahiye",
            "wifi hostel mein bohat slow hai this is unacceptable", "product quality bohat poor hai",
            "yeh service bilkul bekar hai i want a refund", "ek ghanta wait kiya but koi help nahi",
            "lab ke computers hamesha kharab rehte hain", "bhai yeh bohat bura experience tha",
        ],
        "thanks": [
            "thanks bhai bohat shukriya", "thank you yaar aap ne meri bohat help ki",
            "shukriya for the quick reply", "thanks a lot aap ka ehsan",
            "bohat shukria sir really appreciate it", "thank you bhai jaan", "thanks yaar you saved me",
            "aap ka bohat thanks for sharing notes", "much appreciated bhai shukriya",
            "thanks dost ab kaam ho gaya", "jazakallah thank you so much",
            "thank you baji bohat mehrbani", "thanks for the help aap ka shukriya",
            "shukriya sir thanks for your time",
        ],
    },
}

from extra_seeds import EXTRA  # noqa: E402  (second batch of hand-written seeds)

for _lang, _intents in EXTRA.items():
    for _intent, _msgs in _intents.items():
        SEEDS[_lang][_intent] = SEEDS[_lang][_intent] + [m for m in _msgs if m not in SEEDS[_lang][_intent]]

# Neutral wrappers (they carry no intent information on purpose).
PREFIX = {
    "english": ["", "", "ok ", "so ", "um ", "well "],
    "roman_urdu": ["", "", "acha ", "dekho ", "yaar ", "arey ", "ji "],
    "mixed": ["", "", "ok ", "acha ", "yaar ", "so ", "btw "],
}
SUFFIX = {
    "english": ["", "", " today", " tomorrow", " right now", " again", " btw"],
    "roman_urdu": ["", "", " aaj", " kal", " abhi", " dobara", " bhai"],
    "mixed": ["", "", " today", " aaj", " abhi", " tomorrow", " bhai"],
}
PUNCT = ["", "", ".", "!", "?"]  # random on purpose: no label leakage via punctuation

PER_CELL = 350  # target unique rows per (language, intent) cell -> 5,250 rows


SPELLING = {  # word -> alternative spellings people really type
    "please": ["pls", "plz"], "thanks": ["thx", "thnx"], "thank": ["thnk"], "you": ["u"],
    "mujhe": ["mujhay", "mujhy"], "bohat": ["bohot", "bahut"], "shukriya": ["shukria"],
    "kya": ["kia"], "nahi": ["nahin", "nhi"], "aap": ["ap"], "hai": ["hy", "he"],
    "hain": ["hen", "hn"], "kar": ["kr"], "meherbani": ["mehrbani", "meharbani"],
    "kaise": ["kese", "kaisay"], "yaar": ["yar"], "bhai": ["bhae", "bhay"], "tum": ["tm"],
    "kab": ["kb"], "mein": ["main", "me"], "kahan": ["kahaan"],
}


def respell(text: str, p: float = 0.30) -> str:
    out = []
    for w in text.split():
        alts = SPELLING.get(w)
        out.append(random.choice(alts) if alts and random.random() < p else w)
    return " ".join(out)


def elongate(text: str) -> str:
    """Randomly stretch one vowel (yaar -> yaaar) like real chat messages."""
    words = text.split()
    idx = [i for i, w in enumerate(words) if re.search(r"[aeiou]", w)]
    if not idx:
        return text
    i = random.choice(idx)
    w = words[i]
    m = random.choice(list(re.finditer(r"[aeiou]", w)))
    words[i] = w[: m.end()] + w[m.start()] * random.randint(1, 3) + w[m.end():]
    return " ".join(words)


def vary(core: str, lang: str) -> str:
    t = random.choice(PREFIX[lang]) + core + random.choice(SUFFIX[lang])
    t = respell(t)
    if random.random() < 0.10:
        t = elongate(t)
    t = t + random.choice(PUNCT)
    r = random.random()
    if r < 0.25:
        t = t.capitalize()
    elif r < 0.30:
        t = t.upper()
    return t.strip()


def norm_key(t: str) -> str:
    return re.sub(r"[^a-z ]", "", t.lower()).strip()


def build() -> pd.DataFrame:
    rows, seen = [], set()
    for lang, intents in SEEDS.items():
        for intent, cores in intents.items():
            count, tries = 0, 0
            per_core = {i: 0 for i in range(len(cores))}
            while count < PER_CELL and tries < 5000:
                tries += 1
                i = random.randrange(len(cores))
                if per_core[i] >= PER_CELL // len(cores) + 1:  # keep cores balanced
                    continue
                text = vary(cores[i], lang)
                key = norm_key(text)
                if key in seen:
                    continue
                seen.add(key)
                per_core[i] += 1
                count += 1
                rows.append({
                    "text": text, "language": lang, "intent": intent,
                    "base_id": f"{lang}_{intent}_{i:02d}", "source": "seed_template",
                })
    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = build()
    df.to_csv("data/linguamind_dataset.csv", index=False)
    print(df.shape)
    print(df.groupby(["language", "intent"]).size().unstack())
    print(df.sample(8, random_state=1).to_string())
