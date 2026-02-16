#-------------------------------------------------------------------------
# AUTHOR: Khoi Pham
# FILENAME: decision_tree.py
# SPECIFICATION: Train and plot a depth-2 decision tree (entropy) for contact lens data
# FOR: CS 4210- Assignment #1
# TIME SPENT: 3 days
#-------------------------------------------------------------------------

# IMPORTANT NOTE: DO NOT USE ANY ADVANCED PYTHON LIBRARY TO COMPLETE THIS CODE SUCH AS numpy OR pandas.
# You have to work here only with standard dictionaries, lists, and arrays

# importing some Python libraries
from sklearn import tree
import matplotlib.pyplot as plt
import csv

db = []
X = []
Y = []

# reading the data in a csv file
with open('contact_lens.csv', 'r') as csvfile:
    reader = csv.reader(csvfile)
    for i, row in enumerate(reader):
        if i > 0:  # skipping the header
            db.append(row)

# ---------------------------------------------------------
# encode the original categorical training features into numbers and add to X
# X =
# ---------------------------------------------------------
age_vals  = sorted({row[0].strip() for row in db})
spec_vals = sorted({row[1].strip() for row in db})
ast_vals  = sorted({row[2].strip() for row in db})
tear_vals = sorted({row[3].strip() for row in db})

age_map  = {v: i for i, v in enumerate(age_vals)}
spec_map = {v: i for i, v in enumerate(spec_vals)}
ast_map  = {v: i for i, v in enumerate(ast_vals)}
tear_map = {v: i for i, v in enumerate(tear_vals)}

for row in db:
    X.append([
        age_map[row[0].strip()],
        spec_map[row[1].strip()],
        ast_map[row[2].strip()],
        tear_map[row[3].strip()]
    ])

# ---------------------------------------------------------
# encode the original categorical training classes into numbers and add to Y
# Y =
# ---------------------------------------------------------
class_map = {'No': 0, 'Yes': 1}
for row in db:
    Y.append(class_map[row[4].strip()])

# ---------------------------------------------------------
# fitting the depth-2 decision tree to the data using entropy as impurity measure
#clf =
# ---------------------------------------------------------
clf = tree.DecisionTreeClassifier(criterion='entropy', max_depth=2, random_state=0)
clf = clf.fit(X, Y)

#plotting decision tree
tree.plot_tree(clf, feature_names=['Age', 'Spectacle', 'Astigmatism', 'Tear'], class_names=['Yes','No'], filled=True, rounded=True)
plt.show()
