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
from nltk.corpus import stopwords


# Load Dataset
def load_dataset(path_data, path_save):
    df = pd.read_csv(path_data)     # Reading Dataset

    df['email_length'] = df['text_combined'].apply(len)     # Adding email_length column in dataset
    df = df[df['email_length'] < 40000] 
    df = df[df['email_length'] >= 20]        #Filtering Dataset by length

    # Visualizing Phishing vs Legimate emails
    sns.countplot(x ='label',data = df)
    plt.title('Phishing VS Legimate Emails')
    plt.savefig(f"{path_save}/phishing_vs_legimate_email_distribution")
    # plt.show()
    plt.close()

    # Visualizing Dataset By Email length
    plt.figure(figsize=(10,5))
    plt.hist(df[df['email_length'] < 10000]['email_length'],bins=50)
    plt.title("Email Length Distribution (<10000 chars)\n(After Filtering By Length)")
    plt.xlabel("Email Length")
    plt.ylabel("Count")
    plt.savefig(f"{path_save }/email_length_distribution_after.png")
    # plt.show()
    plt.close()
    return df

# Cleaning
def clean_dataset(df, path_save):
    stop_words = set(stopwords.words('english'))

    def clean_text(text):
        text = str(text).lower()

        text = re.sub(r'http\S+', ' ', text)    # urls
        text = re.sub(r'<.*?>', ' ', text)      # html
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)    # non-alphabetic
        text = re.sub(r'\s+', ' ', text)        # remove extra spaces

        words = text.split()
        words = [
            word
            for word in words
            if word not in stop_words
        ]
        return " ".join(words)

    df['cleaned_text'] = df['text_combined'].apply(clean_text)
    df.to_csv(f"{path_save}/cleaned_df.csv", index = False)

    return df


#   TF-IDE Vectorization
def vectorize(df):

    tfidf = TfidfVectorizer(max_features= 5000)
    x = tfidf.fit_transform(df['cleaned_text'])
    y = df['label']

    # train_test split
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size= 0.2, random_state= 42, stratify= y)

    return tfidf, x_train, x_test, y_train, y_test


# visiualization function
def visualize(cm, title, path_save):
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot= True, fmt='d', cmap= 'Blues')
    plt.title(title + " Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(path_save)
    # plt.show()
    plt.close()
    return "Done"

# Model Applications

def baasaic_scoring(y_test, pred):
    accuracy = accuracy_score(y_test, pred)
    precision = precision_score(y_test, pred)
    recall = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    classification = classification_report(y_test, pred)    # classification report
    return accuracy, precision, recall, f1, classification

# #1 Logistic regression
def logistic_regression(x_train, x_test, y_train, y_test, path_save,):
    model = LogisticRegression(max_iter= 1000)   # Configuring Model

    model.fit(x_train, y_train)      # Training Model
    pred = model.predict(x_test)  # Model Predicting
    accuracy, precision, recall, f1, classification = baasaic_scoring(y_test, pred)

    # # confussion matix
    cm = confusion_matrix(y_test, pred)
    # print(lr_cm)

    # # visiualization
    visualize(cm, "Logistic Regression", f"{path_save}/logistic_regression_confusion_matrix.png")
    return {
        "model": model,
        "accuracy": accuracy, 
        "precision": precision, 
        "recall": recall, 
        "f1": f1, 
        "classification": classification
        }

#  #2 Naive Bayes
def naive_bayes(x_train, x_test, y_train, y_test, path_save):
    model = MultinomialNB()

    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    accuracy, precision, recall, f1, classification = baasaic_scoring(y_test, pred)

    # confussion matix
    cm = confusion_matrix(y_test, pred)
    # print(nb_cm)

    # # visiualization
    visualize(cm, "Naive Bayes", f"{path_save}/naive_bayes_confusion_matrix.png")
    return {
        "model": model,
        "accuracy": accuracy, 
        "precision": precision, 
        "recall": recall, 
        "f1": f1, 
        "classification": classification
        }

# #3 Random Forest
def random_forest(x_train, x_test, y_train, y_test, path_save):
    model = RandomForestClassifier(n_estimators= 100, random_state= 42, n_jobs= -1)

    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    accuracy, precision, recall, f1, classification = baasaic_scoring(y_test, pred)

    # # confussion matix
    cm = confusion_matrix(y_test, pred)
    # print(rf_cm)

    # # visiualization
    visualize(cm, "Random Forest", f"{path_save}/random_forest_confusion_matrix.png")

    return {
        "model": model,
        "accuracy": accuracy, 
        "precision": precision, 
        "recall": recall, 
        "f1": f1, 
        "classification": classification
        }


# #4 Neural Network
def neural_network(x_train, x_test, y_train, y_test, path_save):
    model = MLPClassifier(hidden_layer_sizes= (100,), max_iter=300, random_state= 42)

    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    accuracy, precision, recall, f1, classification = baasaic_scoring(y_test, pred)

    # confussion matix
    cm = confusion_matrix(y_test, pred)
    # print(mlp_cm)

    # visiualization
    visualize(cm, "Neural Network", f"{path_save}/neural_network_confusion_matrix.png")

    return {
        "model": model,
        "accuracy": accuracy, 
        "precision": precision, 
        "recall": recall, 
        "f1": f1, 
        "classification": classification
        }


# Feature importance 
def feature_importance(tfidf, model, df_path_save, img_path_save):
    feature_names = tfidf.get_feature_names_out()
    importance = model.feature_importances_

    feature_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    })

    feature_df = feature_df.sort_values(by = "Importance", ascending= False)
    feature_df.to_csv(df_path_save, index= False)

    # Plot Top20 features
    top20 = feature_df.head(20)

    plt.figure(figsize=(10, 6))
    sns.barplot(x= "Importance", y= "Feature", data= top20)
    plt.title("Top 20 Important Feature For Phishing Detection")
    plt.tight_layout()
    plt.savefig(img_path_save)
    # plt.show()
    return

# Saving Comparison Table
# results_df = pd.DataFrame({
#     "Model":[
#         "Logistic Regression",
#         "Naive Bayes",
#         "Random Forest",
#         "Neural Network"
#     ],
#     "Accuracy":[
#         lr_accuracy,
#         nb_accuracy,
#         rf_accuracy,
#         mlp_accuracy
#     ],
#     "Precision":[
#         lr_precision,
#         nb_precision,
#         rf_precision,
#         mlp_precision
#     ],
#     "Recall":[
#         lr_recall,
#         nb_recall,
#         rf_recall,
#         mlp_recall
#     ],
#     "F1 Score":[
#         lr_f1,
#         nb_f1,
#         rf_f1,
#         mlp_f1
#     ]
# })
# results_df.to_csv("output/model_comparisn.csv", index= False)
# print(results_df)