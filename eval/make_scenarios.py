"""Writes eval/scenarios.json: 50 scripted phone calls with the order each should end in.

Each call is a fixed list of caller turns (the caller doesn't adapt to the agent; see README
limitations). `expect.items` is [item_id, size, qty]; size is null for items without sizes.
Categories: simple, multi, size_followup, modify, remove, unavailable, fuzzy, browse, delivery_fee.
"""
import json
from pathlib import Path

YES_EN, YES_HI = "Yes, place it.", "Haan, place kar do."
S = []


def add(id, lang, cat, turns, items, mode, confirmed=True):
    S.append({"id": id, "lang": lang, "category": cat, "turns": turns,
              "expect": {"items": items, "mode": mode, "confirmed": confirmed}})


# ---- English ---------------------------------------------------------------------------
add("en01", "en", "simple", ["Two butter naan and one dal makhani please.", "Pickup.", YES_EN],
    [["butter_naan", None, 2], ["dal_makhani", None, 1]], "pickup")
add("en02", "en", "simple", ["I'd like a paneer butter masala and three tandoori rotis.",
                             "Delivery to 14 Carter Road, Bandra West.", YES_EN],
    [["paneer_butter_masala", None, 1], ["tandoori_roti", None, 3]], "delivery")
add("en03", "en", "size_followup", ["One chicken biryani.", "Full please.", "That's all, pickup.", YES_EN],
    [["chicken_biryani", "full", 1]], "pickup")
add("en04", "en", "size_followup", ["Can I get butter chicken?", "Half.", "And two garlic naan.",
                                    "Delivery, flat 3B, Sea View building, Juhu.", YES_EN],
    [["butter_chicken", "half", 1], ["garlic_naan", None, 2]], "delivery")
add("en05", "en", "multi", ["Chicken tikka, veg manchurian, two sweet lassi and one coke.", "Pickup.", YES_EN],
    [["chicken_tikka", None, 1], ["veg_manchurian", None, 1], ["sweet_lassi", None, 2], ["coke", None, 1]], "pickup")
add("en06", "en", "modify", ["Two butter naan and a dal makhani.", "Actually make it four butter naan.",
                             "Pickup.", YES_EN],
    [["butter_naan", None, 4], ["dal_makhani", None, 1]], "pickup")
add("en07", "en", "remove", ["One paneer tikka and one chicken 65.", "Remove the chicken 65.",
                             "Add a jeera rice instead.", "Pickup.", YES_EN],
    [["paneer_tikka", None, 1], ["jeera_rice", None, 1]], "pickup")
add("en08", "en", "unavailable", ["One rasmalai and one dal makhani.", "Okay, give me two gulab jamun instead.",
                                  "Pickup.", YES_EN],
    [["dal_makhani", None, 1], ["gulab_jamun", None, 2]], "pickup")
add("en09", "en", "fuzzy", ["One panir tikka and a zeera rice.", "Pickup.", YES_EN],
    [["paneer_tikka", None, 1], ["jeera_rice", None, 1]], "pickup")
add("en10", "en", "browse", ["What veg starters do you have?", "I'll take the paneer tikka.",
                             "Pickup.", YES_EN],
    [["paneer_tikka", None, 1]], "pickup")
add("en11", "en", "delivery_fee", ["Just one masala chaas.", "Delivery to 22 Linking Road, Khar.", YES_EN],
    [["masala_chaas", None, 1]], "delivery")
add("en12", "en", "multi", ["Full veg biryani, half chicken biryani and two coke.", "Pickup.", YES_EN],
    [["veg_biryani", "full", 1], ["chicken_biryani", "half", 1], ["coke", None, 2]], "pickup")
add("en13", "en", "modify", ["Three garlic naan.", "Sorry, make that two.", "And a paneer butter masala.",
                             "Pickup.", YES_EN],
    [["garlic_naan", None, 2], ["paneer_butter_masala", None, 1]], "pickup")
add("en14", "en", "remove", ["Two coke and one sweet lassi.", "Remove one coke.", "Pickup.", YES_EN],
    [["coke", None, 1], ["sweet_lassi", None, 1]], "pickup")
add("en15", "en", "simple", ["Can I order chicken 65 for pickup?", YES_EN],
    [["chicken_65", None, 1]], "pickup")
add("en16", "en", "fuzzy", ["One murgh makhani, full, and two butter nan.", "Delivery to 5 Hill Road, Bandra.", YES_EN],
    [["butter_chicken", "full", 1], ["butter_naan", None, 2]], "delivery")
add("en17", "en", "size_followup", ["Veg biryani and a sweet lassi.", "Make the biryani full.", "Pickup.", YES_EN],
    [["veg_biryani", "full", 1], ["sweet_lassi", None, 1]], "pickup")
add("en18", "en", "browse", ["How much is the butter chicken?", "Okay, one full butter chicken and two roti.",
                             "Pickup.", YES_EN],
    [["butter_chicken", "full", 1], ["tandoori_roti", None, 2]], "pickup")
add("en19", "en", "remove", ["Gulab jamun and rasmalai.", "Fine, just the gulab jamun then.", "Pickup.", YES_EN],
    [["gulab_jamun", None, 1]], "pickup")
add("en20", "en", "multi", ["Paneer tikka, dal makhani, jeera rice and three butter naan, for delivery to "
                            "B-204 Lotus Apartments, Andheri East.", YES_EN],
    [["paneer_tikka", None, 1], ["dal_makhani", None, 1], ["jeera_rice", None, 1], ["butter_naan", None, 3]],
    "delivery")
add("en21", "en", "modify", ["Two chicken tikka.", "Change that to one chicken tikka and one paneer tikka.",
                             "Pickup.", YES_EN],
    [["chicken_tikka", None, 1], ["paneer_tikka", None, 1]], "pickup")
add("en22", "en", "simple", ["Four tandoori roti and a dal makhani, pickup please.", YES_EN],
    [["tandoori_roti", None, 4], ["dal_makhani", None, 1]], "pickup")
add("en23", "en", "fuzzy", ["A chicken biriyani, half, and a buttermilk.", "Pickup.", YES_EN],
    [["chicken_biryani", "half", 1], ["masala_chaas", None, 1]], "pickup")
add("en24", "en", "unavailable", ["Do you have rasmalai?", "Then one gulab jamun.", "Pickup.", YES_EN],
    [["gulab_jamun", None, 1]], "pickup")
add("en25", "en", "remove", ["One veg manchurian, one paneer butter masala and two garlic naan.",
                             "Actually skip the manchurian.", "Pickup.", YES_EN],
    [["paneer_butter_masala", None, 1], ["garlic_naan", None, 2]], "pickup")

# ---- Hinglish (romanised, as Whisper or a typist would write it) ----------------------
add("hi01", "hinglish", "simple", ["Do butter naan aur ek dal makhani chahiye.", "Pickup karunga.", YES_HI],
    [["butter_naan", None, 2], ["dal_makhani", None, 1]], "pickup")
add("hi02", "hinglish", "simple", ["Ek paneer butter masala aur teen roti dena.",
                                   "Delivery chahiye, 14 Carter Road, Bandra West.", YES_HI],
    [["paneer_butter_masala", None, 1], ["tandoori_roti", None, 3]], "delivery")
add("hi03", "hinglish", "size_followup", ["Ek chicken biryani.", "Full wala.", "Bas itna, pickup.", YES_HI],
    [["chicken_biryani", "full", 1]], "pickup")
add("hi04", "hinglish", "size_followup", ["Butter chicken milega?", "Half.", "Aur do garlic naan.",
                                          "Delivery, flat 3B, Sea View building, Juhu.", YES_HI],
    [["butter_chicken", "half", 1], ["garlic_naan", None, 2]], "delivery")
add("hi05", "hinglish", "multi", ["Chicken tikka, veg manchurian, do lassi aur ek coke.", "Pickup.", YES_HI],
    [["chicken_tikka", None, 1], ["veg_manchurian", None, 1], ["sweet_lassi", None, 2], ["coke", None, 1]], "pickup")
add("hi06", "hinglish", "modify", ["Do butter naan aur ek dal makhani.", "Nahi, chaar butter naan kar do.",
                                   "Pickup.", YES_HI],
    [["butter_naan", None, 4], ["dal_makhani", None, 1]], "pickup")
add("hi07", "hinglish", "remove", ["Ek paneer tikka aur ek chicken 65.", "Chicken 65 hata do.",
                                   "Uski jagah ek jeera rice daal do.", "Pickup.", YES_HI],
    [["paneer_tikka", None, 1], ["jeera_rice", None, 1]], "pickup")
add("hi08", "hinglish", "unavailable", ["Ek rasmalai aur ek dal makhani.", "Accha, toh do gulab jamun de do.",
                                        "Pickup.", YES_HI],
    [["dal_makhani", None, 1], ["gulab_jamun", None, 2]], "pickup")
add("hi09", "hinglish", "fuzzy", ["Ek panir tikka aur ek zeera rice.", "Pickup.", YES_HI],
    [["paneer_tikka", None, 1], ["jeera_rice", None, 1]], "pickup")
add("hi10", "hinglish", "browse", ["Veg starters mein kya kya hai?", "Paneer tikka de do.", "Pickup.", YES_HI],
    [["paneer_tikka", None, 1]], "pickup")
add("hi11", "hinglish", "delivery_fee", ["Sirf ek masala chaas.", "Delivery, 22 Linking Road, Khar.", YES_HI],
    [["masala_chaas", None, 1]], "delivery")
add("hi12", "hinglish", "multi", ["Full veg biryani, half chicken biryani aur do coke.", "Pickup.", YES_HI],
    [["veg_biryani", "full", 1], ["chicken_biryani", "half", 1], ["coke", None, 2]], "pickup")
add("hi13", "hinglish", "modify", ["Teen garlic naan.", "Sorry, do hi kar do.", "Aur ek paneer butter masala.",
                                   "Pickup.", YES_HI],
    [["garlic_naan", None, 2], ["paneer_butter_masala", None, 1]], "pickup")
add("hi14", "hinglish", "remove", ["Do coke aur ek lassi.", "Ek coke kam kar do.", "Pickup.", YES_HI],
    [["coke", None, 1], ["sweet_lassi", None, 1]], "pickup")
add("hi15", "hinglish", "simple", ["Ek chicken 65 pickup ke liye.", YES_HI],
    [["chicken_65", None, 1]], "pickup")
add("hi16", "hinglish", "fuzzy", ["Ek murgh makhani full, aur do butter nan.", "Delivery, 5 Hill Road, Bandra.", YES_HI],
    [["butter_chicken", "full", 1], ["butter_naan", None, 2]], "delivery")
add("hi17", "hinglish", "size_followup", ["Veg biryani aur ek lassi.", "Biryani full wali.", "Pickup.", YES_HI],
    [["veg_biryani", "full", 1], ["sweet_lassi", None, 1]], "pickup")
add("hi18", "hinglish", "browse", ["Butter chicken kitne ka hai?", "Theek hai, ek full butter chicken aur do roti.",
                                   "Pickup.", YES_HI],
    [["butter_chicken", "full", 1], ["tandoori_roti", None, 2]], "pickup")
add("hi19", "hinglish", "remove", ["Gulab jamun aur rasmalai.", "Theek hai, sirf gulab jamun.", "Pickup.", YES_HI],
    [["gulab_jamun", None, 1]], "pickup")
add("hi20", "hinglish", "multi", ["Paneer tikka, dal makhani, jeera rice aur teen butter naan, delivery "
                                  "B-204 Lotus Apartments, Andheri East.", YES_HI],
    [["paneer_tikka", None, 1], ["dal_makhani", None, 1], ["jeera_rice", None, 1], ["butter_naan", None, 3]],
    "delivery")
add("hi21", "hinglish", "modify", ["Do chicken tikka.", "Nahi, ek chicken tikka aur ek paneer tikka kar do.",
                                   "Pickup.", YES_HI],
    [["chicken_tikka", None, 1], ["paneer_tikka", None, 1]], "pickup")
add("hi22", "hinglish", "simple", ["Chaar roti aur ek dal makhani, pickup.", YES_HI],
    [["tandoori_roti", None, 4], ["dal_makhani", None, 1]], "pickup")
add("hi23", "hinglish", "fuzzy", ["Ek chicken biriyani half aur ek chaach.", "Pickup.", YES_HI],
    [["chicken_biryani", "half", 1], ["masala_chaas", None, 1]], "pickup")
add("hi24", "hinglish", "unavailable", ["Rasmalai hai kya?", "Toh ek gulab jamun.", "Pickup.", YES_HI],
    [["gulab_jamun", None, 1]], "pickup")
add("hi25", "hinglish", "remove", ["Ek veg manchurian, ek paneer butter masala aur do garlic naan.",
                                   "Manchurian rehne do.", "Pickup.", YES_HI],
    [["paneer_butter_masala", None, 1], ["garlic_naan", None, 2]], "pickup")

if __name__ == "__main__":
    out = Path(__file__).parent / "scenarios.json"
    out.write_text(json.dumps(S, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(S)} scenarios to {out}")
