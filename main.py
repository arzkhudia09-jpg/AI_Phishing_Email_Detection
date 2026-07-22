from functions import (load_dataset,
clean_dataset, 
vectorize, 
logistic_regression, 
naive_bayes, 
random_forest, 
neural_network,
feature_importance
)

# Dataset loaded
df = load_dataset("dataset/raw_dataset/phishing_email.csv", "images")

# Cleaning Dataset
# df = clean_dataset(df, "dataset/cleaned_dataset")

# # Vectorizve
# tfidf, x_train, x_test, y_train, y_test = vectorize(df)

# # Model Application
# # #1 Random Forest
# rf_accuracy, rf_precision, rf_recall, rf_f1, rf_classification, rf_model = random_forest(x_train, x_test, y_train, y_test, "output")
# print(rf_accuracy, rf_precision, rf_recall, rf_f1, rf_classification)

# # # #2 Logistic Regression
# # lr_accuracy, lr_precision, lr_recall, lr_f1, lr_classification = logistic_regression(x_train, x_test, y_train, y_test, "output")
# # # print(lr_accuracy, lr_precision, lr_recall, lr_f1, lr_classification)

# # # #3 Neural Network
# # mlp_accuracy, mlp_precision, mlp_recall, mlp_f1, mlp_classification = neural_network(x_train, x_test, y_train, y_test, "output")
# # print(mlp_accuracy, mlp_precision, mlp_recall, mlp_f1, mlp_classification)

# # # #4 Naive Bayes
# # nb_accuracy, nb_precision, nb_recall, nb_f1, nb_classification = naive_bayes(x_train, x_test, y_train, y_test, "output")
# # print(nb_accuracy, nb_precision, nb_recall, nb_f1, nb_classification)


# # Feature importance and top20 feature of model
# feature_importance(tfidf, rf_model, "output/rf_feature_importance.csv", "output/rf_top20_features.png")
