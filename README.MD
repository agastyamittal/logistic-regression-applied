# What is a Logistic Regression?

Logistic Regression is a simple binary classifier (**not** a regression algorithm).

## How does Logistic Regression work?

Logistic Regression models the probability that an input belongs to a certain class and uses a threshold to give the final binary classification.

*In detail:*

Logistic Regression takes in an input vector of features, and calculates the weighted sum, just like Linear Regression. However, it then passes that weighted sum into the sigmoid function: (1)/(1 + e^-z). This outputs a number between 0 and 1, which is the probability the input belongs to class 1. Afterwards, this probability is then passed in a decision rule, which in this case is: 1 if PROBABILITY > 0.5 else 0. This converts the probability to the final binary classification.

*Training:*

The parameters for the weighted sum, w and b, are learned through minimizing cross-entropy loss. Overall, the training proccess is very similar to Linear Regression.

## Learnings

Before adding the scaler on line 11 and using it on line 12, the model returned an overflow error since the weighted sum being passed into the sigmoid resulted in a number that was too large.

Solution: Scaling

Scaling can:
- Prevent overflow errors in exponentials (like my case)
- Prevent biased models since all numbers are on the same scale

*Also:*

Data preproccessing is important.