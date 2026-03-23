import numpy as np
from itertools import permutations

#np.random.seed(126)

pos_lim = 100.0

num_cities = 10
population_size = 100
survive_rate = 0.20

mutation_prob = 0.15

locations = np.random.uniform(-pos_lim, pos_lim, size=(num_cities, 2))

population = np.array([np.random.permutation(num_cities) for _ in range(population_size)])

def inverse_softmax(scores):
    x = -np.array(scores)
    e_x = np.exp(x - np.max(x)) 
    return e_x / e_x.sum()

def fitness(sample):
    score = 0.0
    start_city = locations[0]
    for city in sample:
        city = int(city)
        score += np.linalg.norm(start_city - locations[city])
        start_city = locations[city]
    return score

def choose_new_gen():
    scores = np.zeros(population_size)
    for indx, sample in enumerate(population):
        scores[indx] = fitness(sample)

    # scores /= np.sum(scores)
    # scores = (scores - 1) * -1
    # scores /= np.sum(scores)

    # picks = np.random.choice(population_size, round(population_size * survive_rate), p=scores)

    picks = np.zeros((population_size, 2))
    for indx, score in enumerate(scores):
        picks[indx][0] = score
        picks[indx][1] = indx

    ind = np.lexsort((picks[:,1],picks[:,0]))
    picks = picks[ind]
    picks = picks[0:int(len(picks) * survive_rate)]

    new_gen = np.array(list(map(lambda elm: population[int(elm[1])], picks)))
    return new_gen

def crossover(parent1, parent2):
    child = np.zeros(len(parent1))
    seen = {}

    par = (np.random.uniform() <= 0.5)
    f_par = parent2
    s_par = parent1

    if(par):
        f_par = parent1
        s_par = parent2

    for indx in range(int(len(child)/2)):
        child[indx] = f_par[indx]
        seen[f_par[indx]] = True

    indx = int(len(child)/2)
    for i in range(len(s_par)):
        if(not (s_par[i] in seen)):
            child[indx] = s_par[i]
            indx += 1
       
    
    if(np.random.uniform() < mutation_prob):
        swaps = np.random.choice(len(child), size=2, replace=False)
        child[swaps[0]], child[swaps[1]] = child[swaps[1]], child[swaps[0]]

    #print("parent1:", parent1, "parent2:", parent2, "child:", child)
    #print("parent1:", fitness(parent1), "parent2:", fitness(parent2), "child:", fitness(child))

    return child

def repopulate(new_gen):
    new_population = new_gen.copy()

    probs = np.zeros(len(new_gen))
    for indx, sample in enumerate(new_gen):
        probs[indx] = fitness(sample)

    # probs /= np.sum(probs)
    # probs = (probs - 1) * -1
    # probs /= np.sum(probs)

    probs = inverse_softmax(probs)

    while(len(new_population) < population_size):
        parents = np.random.choice(len(new_gen), size=2, p=probs, replace=False)
        child = crossover(new_gen[parents[0]], new_gen[parents[1]])
        new_population = np.vstack([new_population, child])

    return new_population

def evolve(generations_cnt=1000):
    for i in range(generations_cnt):
        population = repopulate(choose_new_gen())

        if(i % 100 == 0):
            sample = population[0]
            for pop in population:
                if(fitness(pop) < fitness(sample)):
                    sample = pop

            print("random sample", sample, "fitness:", fitness(sample))


evolve(10000)


#optimal result: [0 7 1 3 2 4 8 6 9 5] 464.30743279499825

# cit = np.array([ _ for _ in range(num_cities)])
# best = cit
# score = fitness(best)
# for p in permutations(cit):
#     p = np.array(p)
#     if(fitness(p) < score):
#         best = np.array(p)
#         score = fitness(p)

# print("optimal result:", best, score)