"""
PA4 - TensorFlow Regression
- Part 1: Polynomial Regression (using feature index 2)
- Part 2: Multivariate Regression (all 10 features)

Resources Used
- TensorFlow official documentation (tensorflow.org)
- scikit-learn documentation (scikit-learn.org)
- Claude (Anthropic) for environment setup and debugging

"""

import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

from sklearn.datasets import load_diabetes

# ─────────────────────────────────────────────
# Load Dataset
# ─────────────────────────────────────────────
data = load_diabetes()
X_all = data.data   # shape: (442, 10)
y      = data.target.reshape(-1, 1)  # shape: (442, 1)

feature_names = data.feature_names   # ['age', 'sex', 'bmi', 'bp', 's1'...'s6']


# ═════════════════════════════════════════════
# PART 1: Polynomial Regression
# Feature used: index 2 → 'bmi'
# Model: y = a*x^2 + b*x + c
# ═════════════════════════════════════════════
print("=" * 50)
print("PART 1: Polynomial Regression (feature: bmi)")
print("=" * 50)

tf.reset_default_graph()

# --- Feature engineering ---
x_raw   = X_all[:, 2]                          # shape: (442,)
X_poly  = np.stack([x_raw, x_raw**2], axis=1)  # shape: (442, 2)

# --- Placeholders ---
X_ph      = tf.placeholder(tf.float32, shape=[None, 2], name="X_poly")
y_ph      = tf.placeholder(tf.float32, shape=[None, 1], name="y_label")

# --- Variables ---
W_poly    = tf.Variable(tf.zeros([2, 1]), name="W_poly")
b_poly    = tf.Variable(0.0,             name="b_poly")

# --- Prediction ---
y_pred    = tf.matmul(X_ph, W_poly) + b_poly

# --- Loss & Optimizer ---
loss      = tf.reduce_mean(tf.square(y_pred - y_ph))
optimizer = tf.compat.v1.train.GradientDescentOptimizer(learning_rate=0.1)
train_op  = optimizer.minimize(loss)

# --- Training ---
with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())

    for step in range(1000):
        _, l = sess.run(
            [train_op, loss],
            feed_dict={X_ph: X_poly, y_ph: y}
        )
        if (step + 1) % 100 == 0:
            print(f"  Step {step+1:4d} | Loss: {l:.4f}")

    W_val = sess.run(W_poly).flatten()
    b_val = sess.run(b_poly)

print(f"\nLearned Parameters:")
print(f"  Weight for x   (b): {W_val[0]:.4f}")
print(f"  Weight for x^2 (a): {W_val[1]:.4f}")
print(f"  Bias           (c): {b_val:.4f}")
print(f"\n  Model: y = {W_val[1]:.4f}*x^2 + {W_val[0]:.4f}*x + {b_val:.4f}")


# ═════════════════════════════════════════════
# PART 2: Multivariate Regression
# Uses all 10 features
# Model: y = X @ W + b
# ═════════════════════════════════════════════
print("\n" + "=" * 50)
print("PART 2: Multivariate Regression (all 10 features)")
print("=" * 50)

tf.reset_default_graph()

# --- Placeholders ---
X_ph2     = tf.placeholder(tf.float32, shape=[None, 10], name="X_multi")
y_ph2     = tf.placeholder(tf.float32, shape=[None, 1],  name="y_label")

# --- Variables ---
W_multi   = tf.Variable(tf.zeros([10, 1]), name="W_multi")
b_multi   = tf.Variable(0.0,              name="b_multi")

# --- Prediction ---
y_pred2   = tf.matmul(X_ph2, W_multi) + b_multi

# --- Loss & Optimizer ---
loss2     = tf.reduce_mean(tf.square(y_pred2 - y_ph2))
optimizer2 = tf.compat.v1.train.GradientDescentOptimizer(learning_rate=0.1)
train_op2  = optimizer2.minimize(loss2)

# --- Training ---
with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())

    for step in range(1000):
        _, l = sess.run(
            [train_op2, loss2],
            feed_dict={X_ph2: X_all, y_ph2: y}
        )
        if (step + 1) % 100 == 0:
            print(f"  Step {step+1:4d} | Loss: {l:.4f}")

    W_val2 = sess.run(W_multi).flatten()
    b_val2 = sess.run(b_multi)

print(f"\nLearned Parameters:")
for i, (name, w) in enumerate(zip(feature_names, W_val2)):
    print(f"  W[{i}] ({name:>4}): {w:.4f}")
print(f"  Bias          : {b_val2:.4f}")

largest_idx = np.argmax(np.abs(W_val2))
print(f"\nFeature with largest weight: '{feature_names[largest_idx]}'"
      f" (W = {W_val2[largest_idx]:.4f})")