# CS 4210 Assignment #1 - Decision Tree

## Project Description
Implementation of a depth-2 decision tree using the ID3 algorithm with entropy-based information gain for the Contact Lens dataset. This project demonstrates manual feature encoding, tree training, and visualization using scikit-learn.

## Author
Khoi Pham

## Course
CS 4210 - Machine Learning

## Files Included
- `decision_tree.py` - Main Python script that trains and visualizes the decision tree
- `contact_lens.csv` - Training dataset (10 samples, 4 features, binary classification)
- `Figure_1.png` - Decision tree visualization output

## Dataset Features
- **Age**: Young, Prepresbyopic, Presbyopic
- **Spectacle Prescription**: Myope, Hypermetrope
- **Astigmatism**: Yes, No
- **Tear Production Rate**: Normal, Reduced
- **Target**: Recommended Lenses (Yes/No)

## Requirements
```bash
pip install scikit-learn matplotlib
```

## Usage
```bash
python decision_tree.py
```

## Algorithm Details
- **Model**: Decision Tree Classifier
- **Criterion**: Entropy (information gain)
- **Max Depth**: 2
- **Encoding**: Alphabetical ordering for categorical features

## Output
The script generates a visual tree diagram showing:
- Root split attribute
- Second-level split attributes
- Leaf node predictions (Yes/No)

## Results
The trained depth-2 decision tree achieves optimal splits based on entropy reduction, demonstrating the ID3 algorithm's effectiveness for small categorical datasets.

## Repository
[https://github.com/khoipc305](https://github.com/khoipc305)
