from recommend import recommend_symptoms, co_df

input_symptoms = ['ไอ', 'น้ำมูกไหล']

recommended = recommend_symptoms(input_symptoms, co_df, top_k=5)
print("Input symptoms:", input_symptoms)
print("Recommended symptoms:", recommended)