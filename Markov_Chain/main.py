import numpy as np

data_seed = 123
testing_seed = 456

np.random.seed(data_seed)

seq_len = 30000
num_states = 5

probs = [0.1, 0.05, 0.2, 0.6, 0.05]

seq = np.random.choice(num_states, seq_len, p=probs)

transition_mat = np.zeros((num_states,num_states))

past_state = -1
for curr_state in seq:
    if(past_state != -1):
        transition_mat[past_state][curr_state] += 1
    past_state = curr_state


for row in transition_mat:
    row_sum = sum(row)
    if(row_sum != 0) : row /= row_sum


np.random.seed(testing_seed)

random_walk = np.array([seq[0]])

for i in range(seq_len - 1):
    curr_state = random_walk[-1]
    next_state = np.random.choice(num_states, 1, p=transition_mat[curr_state])
    random_walk = np.append(random_walk, next_state)


def accuracy(arr1, arr2):
    if(len(arr1) != len(arr2)): return 0

    res = 0
    for i in range(len(arr1)):
        res += (arr1[i] == arr2[i])

    return res / len(arr1)

predicted_acc = sum(map(lambda x:x**2, probs))

# print("sequence:", seq)
# print("prediction:", random_walk)

print("accuracy:", accuracy(seq,random_walk))
print("predicted accuracy:", predicted_acc)