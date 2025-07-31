# What is Linear Regression?

Linear Regression is one of the simplest and most widely used techniques in statistics and machine learning. Its goal is to model the relationship between a dependent variable (target) and one or more independent variables (features) by fitting a linear equation to the observed data.

For simple linear regression (with one feature), the model is:

$$
\hat{y} = \beta_1 x + \beta_0
$$

Where:

* $\hat{y}$ is the predicted value
* $x$ is the input
* $\beta_1$ is the slope
* $\beta_0$ is the intercept

## Goal: Minimize the Error

We want to find the best values for $\beta_0$ and $\beta_1$ that minimize the difference between the predicted values $\hat{y}$ and the actual values $y$.

This is done by minimizing a loss function—typically the Mean Squared Error (MSE):

$$
\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

Where:

* $n$ is the number of data points
* $y_i$ is the true value
* $\hat{y}_i$ is the predicted value for $x_i$

## Gradient Descent: How We Learn the Parameters

To minimize the MSE, we use an optimization algorithm called Gradient Descent. The idea is to iteratively update the parameters $\beta_0$ and $\beta_1$ in the direction that reduces the loss.

### Deriving the Gradients

Given the loss function:

$$
L(\beta_1, \beta_0) = \frac{1}{n} \sum_{i=1}^{n} (y_i - (\beta_1 x_i + \beta_0))^2
$$

We compute the partial derivatives (gradients) with respect to $\beta_1$ and $\beta_0$:

$$
\frac{\partial L}{\partial \beta_1} = -\frac{2}{n} \sum_{i=1}^{n} x_i (y_i - (\beta_1 x_i + \beta_0))
$$

$$
\frac{\partial L}{\partial \beta_0} = -\frac{2}{n} \sum_{i=1}^{n} (y_i - (\beta_1 x_i + \beta_0))
$$

These gradients tell us how the loss will change if we adjust the slope or intercept.

### Updating the Parameters

We use these gradients to update the parameters in the opposite direction of the gradient (since we want to reduce the loss):

$$
\beta_1 := \beta_1 - \alpha \cdot \frac{\partial L}{\partial \beta_1}
$$

$$
\beta_0 := \beta_0 - \alpha \cdot \frac{\partial L}{\partial \beta_0}
$$

Where:

* $\alpha$ is the learning rate, a small positive value (e.g., 0.001) that controls the step size.
* The `:=` symbol means we are assigning a new value after the update.

This process is repeated for multiple iterations (epochs).

# Example: Predicting Tips Based on Total Bill

This script implements what was explained above to learn the relationship between two variables: `total_bill` and `tip`, taken from Seaborn's `tips` dataset.

![alt text](https://github.com/benkwan26/linear-regression/blob/main/figure.png "linear regression on tips dataset")

Figure 1: A scatter plot of total bill amounts (black dots) with a red regression line fitted using gradient descent, illustrating the linear relationship learned by the model.