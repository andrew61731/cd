import csv

def load_data(filename):
    with open(filename , 'r') as file:
        data = list(csv.reader(file))
    return data


def candidate_elimination(data):
    num_attributes = len(data[0]) - 1

    # Initialize S and G
    S = ['0'] * num_attributes
    G = [['?'] * num_attributes]

    print("\nInitial S : " , S)
    print("Initial G : " , G)

    for i , instance in enumerate(data):
        attributes = instance[:-1]
        label = instance[-1]

        print(f"\nStep {i + 1} : {instance}")

        # positive Example 
        if label.lower() == "yes":

            # Remove inconsistent hypothesis from G 
            G = [g for g in G if all(
                g[j] == '?' or g[j] == attributes[j] 
                for j in range(num_attributes)
            )]

            # Generalize S 
            for j in range(num_attributes):
                if S[j] == '0':
                    S[j] = attributes[j]
                elif S[j] != attributes[j]:
                    S[j] = '?'
        elif label.lower() == "no":
            new_G = []
            for g in G:
                if all(
                    g[j] == '?' or g[j] == attributes[j] 
                    for j in range(num_attributes)
                ):
                    # Specialize g
                    for j in range(num_attributes):
                        if g[j] == '?':
                            if S[j] != attributes[j]:
                                new_h = g.copy()
                                new_h[j] = S[j]
                                new_G.append(new_h)
                else:
                    new_G.append(g)
            G = new_G

        print("S : " , S)
        print("G : " , G)

    return S , G
            

# Example dataset (can also load from CSV)
data = [
    ['Sunny', 'Warm', 'Normal', 'Strong', 'Warm', 'Same', 'Yes'],
    ['Sunny', 'Warm', 'High', 'Strong', 'Warm', 'Same', 'Yes'],
    ['Rainy', 'Cold', 'High', 'Strong', 'Warm', 'Change', 'No'],
    ['Sunny', 'Warm', 'High', 'Strong', 'Cool', 'Change', 'Yes']
]

final_S, final_G = candidate_elimination(data)

print("\nFinal Specific Hypothesis S:", final_S)
print("Final General Hypotheses G:", final_G)