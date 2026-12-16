from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Starter dataset: 10 kurals (number, Tamil text, English meaning, keywords)
kurals = [
    {"no": 1,
     "tamil": "அகர முதல எழுத்தெல்லாம் ஆதி பகவன் முதற்றே உலகு",
     "meaning": "As A is the first of all letters, God is the first of the world.",
     "tags": "god beginning prayer faith start"},
    {"no": 300,
     "tamil": "வாய்மையின் நல்ல பிற யாதெனின் யாதொன்றும் தீமை இலாத சொலல்",
     "meaning": "Truthfulness is speaking words that cause no harm to anyone.",
     "tags": "truth honest lie speak words harm"},
    {"no": 304,
     "tamil": "நகையும் உவகையும் கொல்லும் சினத்தின் பகையும் உளவோ பிற",
     "meaning": "Anger kills smile and joy. Is there any enemy worse than anger?",
     "tags": "anger angry temper rage enemy joy"},
    {"no": 314,
     "tamil": "இன்னா செய்தாரை ஒறுத்தல் அவர்நாண நன்னயம் செய்து விடல்",
     "meaning": "Punish those who hurt you by doing good to them, so they feel ashamed.",
     "tags": "revenge forgive hurt enemy kindness insult betrayal"},
    {"no": 322,
     "tamil": "பகுத்துண்டு பல்லுயிர் ஓம்புதல் நூலோர் தொகுத்தவற்றுள் எல்லாம் தலை",
     "meaning": "Sharing your food with others and protecting all life is the best virtue.",
     "tags": "share food help charity hunger kindness"},
    {"no": 391,
     "tamil": "கற்க கசடறக் கற்பவை கற்றபின் நிற்க அதற்குத் தக",
     "meaning": "Learn thoroughly what should be learned, then live by what you learned.",
     "tags": "study learn education exam knowledge college student"},
    {"no": 467,
     "tamil": "எண்ணித் துணிக கருமம் துணிந்தபின் எண்ணுவம் என்பது இழுக்கு",
     "meaning": "Think before you begin a task. Thinking after beginning is a fault.",
     "tags": "decision think plan confused choice career"},
    {"no": 595,
     "tamil": "வெள்ளத் தனைய மலர்நீட்டம் மாந்தர்தம் உள்ளத் தனையது உயர்வு",
     "meaning": "The water lily's stem is as long as the water is deep; a person rises as high as their will.",
     "tags": "motivation dream goal ambition confidence aim"},
    {"no": 619,
     "tamil": "தெய்வத்தான் ஆகாது எனினும் முயற்சிதன் மெய்வருத்தக் கூலி தரும்",
     "meaning": "Even if fate does not help, hard work will always give its reward.",
     "tags": "hard work effort failure luck fate try success lazy"},
    {"no": 621,
     "tamil": "இடுக்கண் வருங்கால் நகுக அதனை அடுத்தூர்வது அஃதொப்பது இல்",
     "meaning": "Smile when trouble comes. Nothing defeats trouble like a smile.",
     "tags": "problem trouble sad stress difficulty worry smile tension"},
]

# Step 1: convert text to numbers
documents = [k["meaning"] + " " + k["tags"] for k in kurals]
vectorizer = TfidfVectorizer(stop_words="english")
matrix = vectorizer.fit_transform(documents)

print("Thirukkural Finder - type your situation in English")

while True:
    query = input("\nYour situation (or 'quit'): ")
    if query.lower() == "quit":
        break

    # Step 2: convert the query to numbers, compare with every kural
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, matrix)[0]

    # Step 3: show the top 2 matches
    best = scores.argsort()[::-1][:2]
    if scores[best[0]] == 0:
        print("No match found. Try other words (example: angry, study, failure).")
        continue

    for i in best:
        if scores[i] > 0:
            k = kurals[i]
            print(f"\nKural {k['no']}")
            print(k["tamil"])
            print("Meaning:", k["meaning"])
