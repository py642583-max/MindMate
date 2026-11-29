import streamlit as st
import pandas as pd
import sqlite3
import plotly.express as px
from datetime import datetime, timedelta
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from lime.lime_text import LimeTextExplainer
import random
import re

# ----------------------------------
# 1. PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="MindMate | Mental Wellness",
    page_icon="🧠",
    layout="wide"
)

# ----------------------------------
# 2. DATABASE
# ----------------------------------

def init_db():
    conn = sqlite3.connect("mindmate.db")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS mood_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT,
            mood TEXT,
            confidence REAL,
            explanation TEXT
        )
    """)
    conn.commit()
    conn.close()


def save_mood(mood, confidence, explanation):
    conn = sqlite3.connect("mindmate.db")
    conn.execute(
        """INSERT INTO mood_history
        (date, mood, confidence, explanation)
        VALUES (?, ?, ?, ?)""",
        (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            mood,
            confidence,
            explanation
        )
    )
    conn.commit()
    conn.close()


def get_history():
    conn = sqlite3.connect("mindmate.db")
    df = pd.read_sql_query(
        "SELECT * FROM mood_history ORDER BY date DESC",
        conn
    )
    conn.close()
    return df


def delete_history():
    conn = sqlite3.connect("mindmate.db")
    conn.execute("DELETE FROM mood_history")
    conn.commit()
    conn.close()


init_db()

# ----------------------------------
# 3. SAMPLE TRAINING DATA
# ----------------------------------


training_data = {
    "happy": [
        "I am feeling very happy today",
        "I achieved my goals and feel wonderful",
        "Today was an amazing day",
        "I am excited about my success",
        "I feel joyful and positive",
        "I enjoyed spending time with friends",
        "I am proud of my achievement",
        "Everything is going really well",
        "I feel cheerful and energetic",
        "I am satisfied with my progress",
        "I got great marks in my test today",
        "I am so grateful for my friends",
        "I feel really good about my life",
        "My presentation went better than expected",
        "I laughed a lot with my family",
        "I am looking forward to the weekend",
        "I feel confident and motivated",
        "I finally finished my project and feel great",
        "Life feels bright and full of hope",
        "I am thrilled about the good news",
        "I cannot stop smiling today",
        "I had a wonderful time with my friends",
        "I feel lucky and blessed",
        "I am celebrating a special achievement",
        "Today brought me so much joy",
        "I am excited about my future",
        "I feel loved and appreciated",
        "I received wonderful news",
        "I am enjoying every moment",
        "I feel enthusiastic about life"
    ],

    "sad": [
        "I feel sad and lonely today",
        "Nothing seems to make me happy",
        "I miss my family very much",
        "I feel disappointed and upset",
        "I want to cry today",
        "I feel empty and unhappy",
        "I am feeling low",
        "I had a terrible day",
        "I feel alone and hurt",
        "I am disappointed with myself",
        "I feel like nobody understands me",
        "I cried myself to sleep last night",
        "I have no motivation and feel down",
        "I feel hopeless about everything",
        "I miss the old days so much",
        "I feel left out by my friends",
        "Everything feels pointless and gloomy",
        "I am heartbroken and cannot stop crying",
        "I feel like a failure today",
        "I feel isolated and unwanted",
        "I am unhappy with how things turned out",
        "I feel emotionally exhausted",
        "I wish things were different",
        "I feel forgotten by everyone",
        "I am struggling to find happiness",
        "I feel disappointed about my life",
        "I just want to be alone",
        "I feel hurt by someone's words",
        "I am having a difficult day",
        "I feel miserable and down"
    ],

    "stressed": [
        "I have too many assignments to complete",
        "My exams are creating a lot of pressure",
        "I cannot manage my workload",
        "I am overwhelmed with deadlines",
        "I have too much work to do",
        "I am under academic pressure",
        "My schedule is very hectic",
        "I cannot handle all these tasks",
        "I am struggling with my studies",
        "There is too much pressure on me",
        "I have three submissions due tomorrow",
        "I do not have enough time to finish everything",
        "My workload is crushing me",
        "I am burned out from constant studying",
        "I feel pressure to score high marks",
        "I am buried under assignments and projects",
        "There are too many things on my to do list",
        "I am exhausted from juggling classes and work",
        "Deadlines are piling up and I feel tense",
        "I cannot keep up with my coursework",
        "I have several tasks to finish today",
        "My responsibilities are becoming overwhelming",
        "I am struggling to balance work and study",
        "I feel exhausted because of my workload",
        "I have no time to relax",
        "Everything is happening at once",
        "I am worried about completing my assignments",
        "My daily routine is too demanding",
        "I feel pressured by everyone's expectations",
        "I need a break from all this work"
    ],

    "anxious": [
        "I am worried about my future",
        "I feel nervous about my examination",
        "I keep thinking about what could go wrong",
        "I am afraid of failing",
        "I cannot stop worrying",
        "I feel anxious about tomorrow",
        "I am scared about my results",
        "My mind is full of worries",
        "I feel uncertain about everything",
        "I am nervous about my interview",
        "I am scared that I will fail my exam",
        "My heart races when I think about tomorrow",
        "I cannot sleep because I keep overthinking",
        "I am afraid of what people think of me",
        "I feel restless and on edge",
        "I worry that something bad will happen",
        "I feel panicky before my viva",
        "I am nervous about meeting new people",
        "I keep imagining the worst outcome",
        "I feel tense and uneasy about the results",
        "I am worried about making mistakes",
        "I feel uncomfortable in unfamiliar situations",
        "I keep thinking about the future",
        "I am afraid something will go wrong",
        "My thoughts are racing constantly",
        "I feel nervous for no clear reason",
        "I am worried about my family's safety",
        "I feel uneasy about tomorrow's meeting",
        "I keep doubting myself",
        "I am scared of what might happen"
    ],

    "calm": [
        "I feel peaceful and relaxed",
        "I am enjoying my quiet time",
        "I feel balanced and comfortable",
        "Today I am relaxed",
        "I am happy with my routine",
        "I feel calm and focused",
        "I am enjoying the present moment",
        "I feel refreshed after resting",
        "My mind is peaceful today",
        "I am comfortable with myself",
        "I had a peaceful walk this evening",
        "I feel at ease and content right now",
        "I meditated and feel centered",
        "Everything feels quiet and steady today",
        "I am relaxed and taking things slowly",
        "I feel serene after listening to music",
        "I slept well and feel rested",
        "I feel grounded and in control",
        "I am at peace with how things are going",
        "I feel light and stress free",
        "I am enjoying a quiet morning",
        "My breathing is slow and steady",
        "I feel comfortable with my decisions",
        "I am taking life one day at a time",
        "I feel patient and relaxed",
        "There is no rush today",
        "I feel mentally refreshed",
        "I am sitting peacefully in my room",
        "I feel stable and balanced",
        "I am enjoying this peaceful moment"
    ],

    "angry": [
        "I am very angry today",
        "I am frustrated with everyone",
        "That situation made me furious",
        "I feel irritated and annoyed",
        "I am upset about what happened",
        "I cannot control my frustration",
        "I am angry about this problem",
        "This is extremely annoying",
        "I feel irritated with my classmates",
        "I am really frustrated",
        "I am furious about how I was treated",
        "I hate when people ignore my opinion",
        "I am so mad at my group mates",
        "I feel enraged by this unfair decision",
        "People keep disrespecting me and I am fed up",
        "I lost my temper today",
        "I am sick of being blamed for everything",
        "I feel resentful and bitter",
        "This situation makes my blood boil",
        "I am outraged by what they said",
        "I cannot stand this unfair treatment",
        "I am annoyed by everyone's behavior",
        "I feel disrespected and angry",
        "That comment made me really mad",
        "I am tired of being ignored",
        "I feel furious about this mistake",
        "Nobody listens to what I say",
        "I am irritated by this situation",
        "I am fed up with these problems",
        "I feel angry and disappointed"
    ]
}

texts = []
labels = []

for mood, sentences in training_data.items():
    texts.extend(sentences)
    labels.extend([mood] * len(sentences))


# ----------------------------------
# 4. TRAIN MACHINE LEARNING MODEL
# ----------------------------------


@st.cache_resource
def train_model():

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True
        )),

        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    # Split data for evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    # Train on training data
    model.fit(X_train, y_train)

    # Evaluate on unseen test data
    predictions = model.predict(X_test)

    print("\n========== MINDMATE MODEL EVALUATION ==========")
    print("Accuracy:", accuracy_score(y_test, predictions))
    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))
    print("================================================")

    # Retrain using all available data for the application
    model.fit(texts, labels)

    return model



model = train_model()
explainer = LimeTextExplainer(
    class_names=list(model.classes_)
)

# ----------------------------------
# 5. MOOD PREDICTION + EXPLANATION
# ----------------------------------

def predict_mood(message):

    probabilities = model.predict_proba([message])[0]

    best_index = probabilities.argmax()
    mood = model.classes_[best_index]
    confidence = float(probabilities[best_index])

    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    transformed = vectorizer.transform([message])
    coefficients = classifier.coef_[best_index]

    contributions = transformed.multiply(coefficients).toarray()[0]
    feature_names = vectorizer.get_feature_names_out()
    ranked = contributions.argsort()[::-1]

    keywords = [
        feature_names[i]
        for i in ranked
        if contributions[i] > 0
        and feature_names[i] in message.lower()
    ][:5]

    if not keywords:
        keywords = [
            feature_names[i]
            for i in ranked
            if contributions[i] > 0
        ][:3]

    explanation = (
        ", ".join(keywords)
        if keywords else "General language patterns"
    )

    return mood, confidence, explanation


@st.cache_data(show_spinner="Analyzing your message...")
def explain_with_lime(message):

    probabilities = model.predict_proba([message])[0]

    predicted_index = probabilities.argmax()
    predicted_mood = model.classes_[predicted_index]

    lime_exp = explainer.explain_instance(
        message,
        model.predict_proba,
        labels=[predicted_index],
        num_features=6,
        num_samples=500
    )

    features = lime_exp.as_list(label=predicted_index)

    explanation_df = pd.DataFrame(
        features,
        columns=["Feature", "Contribution"]
    )

    return (
        predicted_mood,
        float(probabilities[predicted_index]),
        explanation_df
    )


# ----------------------------------
# 6. SAFETY CHECK
# ----------------------------------

def safety_check(message):

    text = message.lower()

    crisis_patterns = [
        r"\bkill myself\b",
        r"\bsuicide\b",
        r"\bend my life\b",
        r"\bself harm\b",
        r"\bhurt myself\b",
        r"\bwant to die\b"
    ]

    return any(
        re.search(pattern, text)
        for pattern in crisis_patterns
    )


# ----------------------------------
# 7. EMPATHETIC CHATBOT
# ----------------------------------

responses = {
    "happy": [
        "That sounds wonderful! What made your day special?",
        "I am glad you are feeling positive. Keep celebrating your progress!"
    ],

    "sad": [
        "I am sorry things feel difficult right now. Would you like to talk about what happened?",
        "It is okay to have difficult days. You do not have to figure everything out at once."
    ],

    "stressed": [
        "It sounds like you have a lot on your plate. Would breaking your tasks into smaller steps help?",
        "Take a small pause. We can think through your priorities together."
    ],

    "anxious": [
        "Uncertainty can feel difficult. Would you like to talk about what is worrying you?",
        "Try taking a slow, comfortable breath. We can approach things one step at a time."
    ],

    "calm": [
        "That is lovely! What is helping you feel peaceful today?",
        "It is great that you are making time for yourself."
    ],

    "angry": [
        "It sounds like something really frustrated you. Would you like to share what happened?",
        "It may help to pause before reacting. I am here to listen."
    ]
}


# ---- Friend-style support for stress / low mood / worry ----

SUPPORT_TOPICS = {
    "low": r"\b(depress\w*|hopeless|worthless|numb|no motivation|lost interest|nothing matters|feel down|so low)\b",
    "stress": r"\b(stress\w*|tension|tense|pressure|overwhelm\w*|burn(?:ed|t)? ?out|deadline\w*|too much work)\b",
    "worry": r"\b(worr\w*|anxious|anxiety|nervous|scared|afraid|panic\w*|overthink\w*|uneasy)\b"
}

support_plans = {
    "low": {
        "openers": [
            "Hey, I'm really glad you told me this. Feeling this low is heavy, and you don't have to carry it alone.",
            "I hear you, and I'm sorry it feels like this right now. What you feel is real, and it matters."
        ],
        "tips": [
            "Message or call one person you trust, even just to say 'I'm not okay today'.",
            "Set one tiny goal for today, like a glass of water, a shower or a 10 minute walk. Small wins count.",
            "Get some daylight and gentle movement. A short walk outside can lift your energy a little.",
            "Try to keep your sleep and meal times steady, even if you don't feel like it.",
            "Write down what's on your mind for 5 minutes. Getting it out of your head can make it lighter.",
            "Take a break from doom-scrolling and comparing yourself with others online."
        ],
        "closer": (
            "If this heavy feeling has lasted more than two weeks, please talk to a "
            "counsellor or doctor. That is a sign of strength, not weakness. "
            "Want to tell me what has been weighing on you the most?"
        )
    },

    "stress": {
        "openers": [
            "Ugh, that sounds exhausting. Anyone would feel the pressure with that much going on.",
            "I get it, that's a lot to deal with. Let's make it feel a bit more manageable together."
        ],
        "tips": [
            "Do a quick brain dump: write every task down, then pick just your top 3 for today.",
            "Try 25 minutes of focus, then a 5 minute break. Repeat. Starting is the hardest part.",
            "Do a few rounds of slow breathing. The Breathing Exercise page in this app can guide you.",
            "Take a 10 minute walk or stretch. Your mind works better after moving.",
            "If something can wait or be shared, ask for an extension or help. It's okay to ask.",
            "Protect your sleep tonight. Tired minds make everything feel bigger."
        ],
        "closer": "Which task is stressing you the most right now? We can break it down together."
    },

    "worry": {
        "openers": [
            "I'm here. Worrying thoughts can feel loud, but they are not facts.",
            "That sounds really uncomfortable. Let's slow things down together for a moment."
        ],
        "tips": [
            "Write your worries down, then split them into 'I can control this' and 'I can't control this'.",
            "Try the 5-4-3-2-1 trick: name 5 things you see, 4 you feel, 3 you hear, 2 you smell, 1 you taste.",
            "Breathe in for 4 and out for 6, a few times. The Breathing Exercise page can guide you.",
            "Pick one small action you can take today for the thing worrying you, and leave the rest for later.",
            "Talk to a friend or family member. Saying worries out loud often shrinks them.",
            "Limit news and social media for a while if they are feeding the worry."
        ],
        "closer": "What is the one thing worrying you the most right now?"
    }
}


def detect_support_topic(message, mood):

    text = message.lower()

    for topic, pattern in SUPPORT_TOPICS.items():
        if re.search(pattern, text):
            return topic

    return {
        "sad": "low",
        "stressed": "stress",
        "anxious": "worry"
    }.get(mood)


def build_support_reply(topic):

    plan = support_plans[topic]

    tips = random.sample(plan["tips"], 3)
    tips_text = "\n".join(f"- {tip}" for tip in tips)

    return (
        f"{random.choice(plan['openers'])}\n\n"
        f"**A few things that might help:**\n{tips_text}\n\n"
        f"{plan['closer']}"
    )
def is_wellness_related(message):

    wellness_words = [
        "feel", "feeling", "emotion", "mood",
        "happy", "sad", "angry", "stress",
        "stressed", "anxiety", "anxious",
        "worry", "worried", "nervous",
        "depressed", "lonely", "hopeless",
        "mental health", "self care", "sleep",
        "motivation", "confidence", "overthinking",
        "panic", "pressure", "tired", "upset",
        "calm", "peaceful", "frustrated",
        "breathing", "relax", "relationship",
        "family", "friend", "exam", "work"
    ]

    message = message.lower()

    return any(word in message for word in wellness_words)


def chatbot_reply(message, mood):

    if safety_check(message):
        return (
            "I am really sorry you are going through this. "
            "Your safety matters. If you may hurt yourself or are in "
            "immediate danger, contact local emergency services or go "
            "to the nearest emergency department now. If possible, "
            "reach out to someone you trust and stay with them. "
            "In India, you can call Tele-MANAS at 14416. "
            "You deserve support from a trained mental health professional."
        )

    if not is_wellness_related(message):
        return (
            "I'm MindMate, your emotional wellness companion. 💙 "
            "I'm designed to help with feelings, stress, anxiety, mood, "
            "and positive mental well-being. I may not be able to answer "
            "every general question, but I'm always here to listen. "
            "Is there something on your mind?"
        )

    topic = detect_support_topic(message, mood)

    if topic:
        return build_support_reply(topic)

    return random.choice(responses[mood])


# ----------------------------------
# 8. SIDEBAR
# ----------------------------------

st.sidebar.title("🧠 MindMate")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "AI Companion",
        "Mood Analytics",
        "Weekly Summary",
        "Breathing Exercise",
        "About Project"
    ]
)

st.sidebar.info(
    "A student well-being companion. "
    "Not a medical diagnosis or replacement for professional care."
)


# ----------------------------------
# 9. HOME PAGE
# ----------------------------------


if page == "Home":

    st.title("🌱 Welcome to MindMate")

    st.markdown(
        """
        <div style="
            background: linear-gradient(120deg, #153448, #287D8E);
            padding: 35px;
            border-radius: 18px;
            color: white;
            margin-bottom: 25px;
        ">
            <h1 style="color:white;">Your Mind Matters 💙</h1>
            <h3 style="color:#E0F7FA;">
                A safe space to express, reflect and grow.
            </h3>
            <p style="font-size:17px;color:#E0F7FA;">
                Take a moment for yourself. Talk freely,
                explore your thoughts and focus on your well-being.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    df = get_history()

    st.subheader("📊 Your MindMate Overview")

    col1, col2 = st.columns(2)

    col1.metric("📝 Total Mood Entries", len(df))

    if not df.empty:
        col2.metric(
            "🌟 Latest Recorded Mood",
            df.iloc[0]["mood"].title()
        )
    else:
        col2.metric("🌟 Latest Recorded Mood", "Not recorded")

    st.divider()

    st.subheader("✨ Explore Your Wellness Space")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div style="background:#E8F4F8;padding:20px;
            border-radius:12px;min-height:145px;">
                <h2>🧠 AI Mood Detection</h2>
                <p>Explore emotional patterns through AI-powered
                text analysis.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            """
            <div style="background:#E8F4F8;padding:20px;
            border-radius:12px;min-height:145px;">
                <h2>📈 Mood Analytics</h2>
                <p>View your recorded mood history and
                understand your emotional trends.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div style="background:#E8F4F8;padding:20px;
            border-radius:12px;min-height:145px;">
                <h2>💬 AI Companion</h2>
                <p>Share your thoughts and receive
                supportive responses.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            """
            <div style="background:#E8F4F8;padding:20px;
            border-radius:12px;min-height:145px;">
                <h2>🌬️ Breathing Exercise</h2>
                <p>Take a mindful break with guided
                breathing exercises.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    st.subheader("💙 A Thought for Today")

    quotes = [
        "You don't have to be perfect to make progress.",
        "Small steps every day lead to big changes.",
        "Your feelings are valid. Give yourself time.",
        "Believe in yourself, even on difficult days.",
        "Take a deep breath. You are doing your best."
    ]

    today_quote = quotes[datetime.now().timetuple().tm_yday % len(quotes)]

    st.info(f"✨ {today_quote}")

    st.success(
        "Remember: Taking care of your mind is just as important "
        "as taking care of your body."
    )


# ----------------------------------
# 10. AI COMPANION PAGE
# ----------------------------------

elif page == "AI Companion":

    st.title("💬 AI Mental Well-being Companion")

    st.write(
        "Tell me how you feel. There is no need to "
        "find the perfect words."
    )

    consent = st.checkbox(
        "I agree to save my mood prediction in my local mood history."
    )

    if "chat" not in st.session_state:
        st.session_state.chat = []

    for item in st.session_state.chat:
        with st.chat_message(item["role"]):
            st.write(item["content"])

    user_input = st.chat_input("How are you feeling today?")

    if user_input:

        mood, confidence, explanation = predict_mood(user_input)
        reply = chatbot_reply(user_input, mood)

        st.session_state.chat.append(
            {"role": "user", "content": user_input}
        )
        st.session_state.chat.append(
            {"role": "assistant", "content": reply}
        )

        if consent and not safety_check(user_input):
            save_mood(mood, confidence, explanation)

        st.rerun()

    # Show latest analysis separately
    last_user = next(
        (
            x["content"]
            for x in reversed(st.session_state.chat)
            if x["role"] == "user"
        ),
        None
    )

    if (
    last_user
    and not safety_check(last_user)
    and is_wellness_related(last_user)
):

        st.divider()
        st.subheader("🔍 Explainable Mood Analysis")

        mood, confidence, explanation_df = explain_with_lime(last_user)

        col1, col2 = st.columns(2)
        col1.metric("Predicted Mood", mood.title())
        col2.metric("Model Confidence", f"{confidence * 100:.1f}%")

        st.write("### Why did the AI predict this mood?")

        st.caption(
            "LIME identifies words and features that influenced "
            "the model's prediction for this particular message."
        )

        st.dataframe(
            explanation_df,
            width="stretch",
            hide_index=True
        )

        fig = px.bar(
            explanation_df,
            x="Contribution",
            y="Feature",
            orientation="h",
            title="LIME Feature Contributions",
            color="Contribution",
            color_continuous_scale="RdYlGn"
        )

        st.plotly_chart(fig, width="stretch")

        st.info(
            "This is a tentative model prediction, not a clinical "
            "assessment of your emotions. You can disagree with it."
        )


# ----------------------------------
# 11. MOOD ANALYTICS PAGE
# ----------------------------------

elif page == "Mood Analytics":

    st.title("📊 Your Mood Analytics")

    df = get_history()

    if df.empty:

        st.info(
            "No mood records yet. Visit AI Companion "
            "and enable mood-history saving."
        )

    else:

        df["date"] = pd.to_datetime(df["date"])

        mood_counts = (
            df["mood"]
            .value_counts()
            .reset_index()
        )

        mood_counts.columns = ["Mood", "Count"]

        st.subheader("Mood Distribution")

        fig = px.pie(
            mood_counts,
            names="Mood",
            values="Count",
            hole=0.4,
            title="Your recorded mood distribution"
        )

        st.plotly_chart(fig, width="stretch")

        st.subheader("Mood History")

        fig2 = px.scatter(
            df.sort_values("date"),
            x="date",
            y="mood",
            color="mood",
            title="Mood entries over time"
        )

        st.plotly_chart(fig2, width="stretch")

        st.subheader("Recent Records")

        st.dataframe(
            df[["date", "mood", "confidence", "explanation"]],
            width="stretch"
        )

        st.divider()
        st.subheader("🗑️ Manage Your Data")

        confirm_delete = st.checkbox(
            "I understand this will permanently delete all my saved mood history."
        )

        if st.button("Delete all mood history", disabled=not confirm_delete):
            delete_history()
            st.toast("Your mood history has been deleted.")
            st.rerun()


# ----------------------------------
# 11B. WEEKLY SUMMARY PAGE
# ----------------------------------

elif page == "Weekly Summary":

    st.title("📅 Your Weekly Summary")

    df = get_history()

    if df.empty:

        st.info(
            "No mood records yet. Visit AI Companion "
            "and enable mood-history saving."
        )

    else:

        df["date"] = pd.to_datetime(df["date"])
        cutoff = datetime.now() - timedelta(days=7)
        week = df[df["date"] >= cutoff]

        if week.empty:

            st.info("No entries in the last 7 days.")

        else:

            top_mood = week["mood"].mode()[0]

            col1, col2, col3 = st.columns(3)
            col1.metric("Entries (last 7 days)", len(week))
            col2.metric("Most Frequent Mood", top_mood.title())
            col3.metric(
                "Avg. Model Confidence",
                f"{week['confidence'].mean() * 100:.1f}%"
            )

            daily = (
                week.assign(day=week["date"].dt.date.astype(str))
                .groupby(["day", "mood"])
                .size()
                .reset_index(name="Count")
            )

            fig = px.bar(
                daily,
                x="day",
                y="Count",
                color="mood",
                title="Moods per day (last 7 days)",
                labels={"day": "Date"}
            )

            st.plotly_chart(fig, width="stretch")

            tips = {
                "happy": "You had a lot of positive moments this week. Notice what helped and try to repeat it.",
                "sad": "This week seems to have had some low moments. Talking to a friend, family member or counsellor can help.",
                "stressed": "Your week looks busy and pressured. Try planning small breaks and prioritising tasks.",
                "anxious": "Worry showed up often this week. The Breathing Exercise page may help you slow down.",
                "calm": "You had a peaceful week. Keep up the routines that help you feel balanced.",
                "angry": "Frustration came up often this week. A short pause or a walk can help before reacting."
            }

            st.info(tips.get(top_mood, "Take care of yourself this week."))

            st.caption(
                "This summary is based on model predictions of your messages. "
                "It is a reflection tool, not a clinical assessment."
            )


# ----------------------------------
# 11C. BREATHING EXERCISE PAGE
# ----------------------------------

elif page == "Breathing Exercise":

    st.title("🌬️ Guided Breathing")

    st.write(
        "Sit comfortably, relax your shoulders and follow the prompts. "
        "Breathe gently through your nose if you can."
    )

    patterns = {
        "Box breathing (4-4-4-4)": [
            ("Breathe in", 4),
            ("Hold", 4),
            ("Breathe out", 4),
            ("Hold", 4)
        ],
        "4-7-8 breathing": [
            ("Breathe in", 4),
            ("Hold", 7),
            ("Breathe out", 8)
        ],
        "Calm breathing (4-6)": [
            ("Breathe in", 4),
            ("Breathe out", 6)
        ]
    }

    choice = st.selectbox("Choose a pattern", list(patterns.keys()))
    cycles = st.slider("Number of cycles", 1, 10, 3)

    st.caption(
        "If you feel dizzy or uncomfortable, stop and breathe normally."
    )

    
    if "breathing_running" not in st.session_state:
        st.session_state.breathing_running = False

    def start_breathing():
        st.session_state.breathing_running = True

    def stop_breathing():
        st.session_state.breathing_running = False

    if not st.session_state.breathing_running:
        st.button(
            "▶ Start Breathing",
            key="start_breathing",
            on_click=start_breathing
        )
    else:
        st.button(
            "⏹ Stop Breathing",
            key="stop_breathing",
            on_click=stop_breathing
        )

        status = st.empty()
        progress = st.progress(0)

        for cycle in range(1, cycles + 1):
            for phase, seconds in patterns[choice]:
                for s in range(1, seconds + 1):

                    if not st.session_state.breathing_running:
                        break

                    status.markdown(
                        f"## {phase}... {seconds - s + 1}\n"
                        f"Cycle {cycle} of {cycles}"
                    )

                    progress.progress(s / seconds)
                    time.sleep(1)

                if not st.session_state.breathing_running:
                    break

            if not st.session_state.breathing_running:
                break

        if st.session_state.breathing_running:
            st.session_state.breathing_running = False
            progress.empty()
            status.success(
                "Well done. Take a moment to notice how you feel."
            )
            st.rerun()



# ----------------------------------
# 12. ABOUT PAGE
# ----------------------------------

elif page == "About Project":

    st.title("About MindMate")

    st.write("""
    **Project:** Mental Well-Being Companion with
    Explainable Mood Tracking.

    **Subject:** CSE 276

    **Technologies:**
    - Python
    - Streamlit
    - Scikit-learn
    - Natural Language Processing
    - TF-IDF
    - Logistic Regression
    - LIME (Explainable AI)
    - SQLite
    - Plotly

    **Objective:**

    To create a supportive student-focused application
    that identifies possible emotional patterns in text,
    explains its predictions and helps students reflect
    on their well-being.

    This system is not a clinical diagnostic tool.
    """)

    st.success("Developed as a CSE 278 academic project.")
