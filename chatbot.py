import nltk
import string
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))
faq_data = {
    "What is your return policy?":
        "You can return products within 30 days.",
    "How can I track my order?":
        "Use the tracking link sent to your email.",
    "Do you offer cash on delivery?":
        "Yes, cash on delivery is available in selected areas.",
    "How long does shipping take?":
        "Shipping usually takes 3-5 business days.",
    "What payment methods are accepted?":
        "We accept credit cards, debit cards, UPI, and PayPal."
}
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)
questions = list(faq_data.keys())
processed_questions = [preprocess(q) for q in questions]
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(processed_questions)

def chatbot(user_input):
    processed_input = preprocess(user_input)
    input_vector = vectorizer.transform([processed_input])
    similarity = cosine_similarity(input_vector, question_vectors)
    best_match_index = similarity.argmax()
    best_score = similarity[0][best_match_index]
    if best_score < 0.2:
        return "Sorry, I could not understand your question."
    matched_question = questions[best_match_index]
    return faq_data[matched_question]
print("===================================")
print("       FAQ CHATBOT STARTED")
print("===================================")
print("Type 'exit' to stop the chatbot.\n")
while True:
    user_question = input("You: ")
    if user_question.lower() == 'exit':
        print("Chatbot: Goodbye!")
        break
    response = chatbot(user_question)
    print("Chatbot:", response)