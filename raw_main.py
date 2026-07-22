import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import re
import nltk 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier


df = pd.read_csv("dataset/raw_dataset/phishing_email.csv")

# print(df.shape)
df.head()

# print(df.info())
# print(df.isnull().sum())
# print(df['label'].value_counts())
# print(df['label'].value_counts(normalize=True)*100)

df['email_length'] = df['text_combined'].apply(len)
df = df[df['email_length'] < 40000]
df = df[df['email_length'] >= 20]
# print(df['email_length'].describe())

# sns.countplot(x ='label',data = df)
# plt.title('Phishing VS Legimate Emails')
# plt.savefig("images/phishing_vs_legimate_email_distribution")
# plt.show()

# plt.hist(df['email_length'], bins=50)
# plt.title("Email Length Distributiion")
# plt.savefig("images/email_length_distribution.png")

# print(df.sort_values(
#     by='email_length',
#     ascending=False
# )[['email_length']].head(10))

# print(df['email_length'].quantile(
#     [0.90,0.95,0.99,0.999]
# ))
# plt.figure(figsize=(10,5))

# plt.hist(
#     df[df['email_length'] < 10000]['email_length'],
#     bins=50
# )

# plt.title("Email Length Distribution (<10000 chars)")
# plt.xlabel("Email Length")
# plt.ylabel("Count")
# plt.savefig("images/email_1000_charlength.png")
# plt.show()

# original_rows = len(df)
# print("Remaining: ", len(df))
# print("Removed: ", original_rows - len(df))

# Cleaning
from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()

    # urls
    text = re.sub(r'http\S+', ' ', text)
    # html
    text = re.sub(r'<.*?>', ' ', text)
    # non-alphabetic
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    # remove extra spaces
    text = re.sub(r'\s+', ' ', text)

    words = text.split()

    words = [
        word
        for word in words
        if word not in stop_words
    ]
    return " ".join(words)


df['cleaned_text'] = df['text_combined'].apply(clean_text)
df.to_csv("dataset/cleaned_dataset/cleaned_df.csv", index = False)

# print("Datasset shape: ", df.shape)
# print(df[["text_combined", "cleaned_text"]].head(3))


#   TF-IDE Vectorization

tfidf = TfidfVectorizer(max_features= 5000)
x = tfidf.fit_transform(df['cleaned_text'])
y = df['label']

# print("Feature matrix shape: ", x.shape)
# print(tfidf.get_feature_names_out()[:20])


# train_test split

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size= 0.2, random_state= 42, stratify= y)

# print("X_TRAIN Shape:", x_train.shape)
# print("X_TEST Shape:", x_test.shape)

# visiualization function
def visualize(cm, title, name):
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot= True, fmt='d', cmap= 'Blues')
    plt.title(title + " Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"output/{name}_confusion_matrix.png")
    plt.show()
    return "Done"


# Model Applications

# #1 Logistic regression
lr_model = LogisticRegression(max_iter= 1000)

lr_model.fit(x_train, y_train)
lr_pred = lr_model.predict(x_test)

lr_accuracy = accuracy_score(y_test, lr_pred)
lr_precision = precision_score(y_test, lr_pred)
lr_recall = recall_score(y_test, lr_pred)
lr_f1 = f1_score(y_test, lr_pred)
lr_classification = classification_report(y_test, lr_pred)  # classification report

# print("Accuracy :", lr_accuracy)
# print("Precision:", lr_precision)
# print("Recall   :", lr_recall)
# print("F1 Score :", lr_f1)
# print(lr_classification)

# # confussion matix
lr_cm = confusion_matrix(y_test, lr_pred)
# print(lr_cm)

# # visiualization
# visulize(lr_cm, "Logistic Regression", "logistic_regression")

#  #2 Naive Bayes
nb_model = MultinomialNB()

nb_model.fit(x_train, y_train)
nb_pred = nb_model.predict(x_test)

nb_accuracy = accuracy_score(y_test, nb_pred)
nb_precision = precision_score(y_test, nb_pred)
nb_recall = recall_score(y_test, nb_pred)
nb_f1 = f1_score(y_test, nb_pred)
nb_classification = classification_report(y_test, nb_pred)

# print("Accuracy :", nb_accuracy)
# print("Precision:",nb_precision)
# print("Recall   :", nb_recall)
# print("F1 Score :", nb_f1)
# print(nb_classification)     # classification report

# # confussion matix
nb_cm = confusion_matrix(y_test, nb_pred)
# print(nb_cm)

# # visiualization
# visulize(nb_cm, "Naive Bayes", "naive_bayes")

# #3 Random Forest
rf_model = RandomForestClassifier(n_estimators= 100, random_state= 42, n_jobs= -1)

rf_model.fit(x_train, y_train)
rf_pred = rf_model.predict(x_test)

rf_accuracy = accuracy_score(y_test, rf_pred)
rf_precision = precision_score(y_test, rf_pred)
rf_recall = recall_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred)
rf_classification = classification_report(y_test,rf_pred)

# print("Accuracy :", rf_accuracy)
# print("Precision:",rf_precision)
# print("Recall   :", rf_recall)
# print("F1 Score :", rf_f1)
# print(rf_classification)      # classification report

# # confussion matix
rf_cm = confusion_matrix(y_test, rf_pred)
# print(rf_cm)

# # visiualization
# visualize(rf_cm, "Random Forest", "random_forest")


# #4 Neural Network
mlp_model = MLPClassifier(hidden_layer_sizes= 100, max_iter=300, random_state= 42)

mlp_model.fit(x_train, y_train)
mlp_pred =mlp_model.predict(x_test)

mlp_accuracy = accuracy_score(y_test, mlp_pred)
mlp_precision = precision_score(y_test, mlp_pred)
mlp_recall = recall_score(y_test, mlp_pred)
mlp_f1 = f1_score(y_test, mlp_pred)
mlp_classification = classification_report(y_test, mlp_pred)

# print("Accuracy :", mlp_accuracy)
# print("Precision:", mlp_precision)
# print("Recall   :", mlp_recall)
# print("F1 Score :", mlp_f1)
# print(mlp_classification)     # classification report

# confussion matix
mlp_cm = confusion_matrix(y_test, mlp_pred)
# print(mlp_cm)

# visiualization
# visualize(mlp_cm, "Neural Network", "neural_network")



# Feature importance (Random Forest)

feature_names = tfidf.get_feature_names_out()
importance = rf_model.feature_importances_

feature_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

feature_df = feature_df.sort_values(by = "Importance", ascending= False)

print(feature_df.head(20))

# Plot Top20 features
top20 = feature_df.head(20)

plt.figure(figsize=(10, 6))
sns.barplot(x= "Importance", y= "Feature", data= top20)
plt.title("Top 20 Important Feature For Phishing Detection")
plt.tight_layout()
plt.savefig("images/top20_features.png")
plt.show()

# Saving Comparison Table
results_df = pd.DataFrame({
    "Model":[
        "Logistic Regression",
        "Naive Bayes",
        "Random Forest",
        "Neural Network"
    ],
    "Accuracy":[
        lr_accuracy,
        nb_accuracy,
        rf_accuracy,
        mlp_accuracy
    ],
    "Precision":[
        lr_precision,
        nb_precision,
        rf_precision,
        mlp_precision
    ],
    "Recall":[
        lr_recall,
        nb_recall,
        rf_recall,
        mlp_recall
    ],
    "F1 Score":[
        lr_f1,
        nb_f1,
        rf_f1,
        mlp_f1
    ]
})
results_df.to_csv("output/model_comparisn.csv", index= False)
print(results_df)