import statsmodels.api as sm

# results = sm.load("C:\\folders\\final-project-abdullahmehta\\bld\\estimation_results\\trust_most_ols.pickle")
# print(results.summary())

# results = sm.load("C:\\folders\\final-project-abdullahmehta\\bld\\estimation_results\\trust_personally_ols.pickle")
# print(results.summary())

# results = sm.load("C:\\folders\\final-project-abdullahmehta\\bld\\estimation_results\\trust_strangers_ols.pickle")
# print(results.summary())

results = sm.load("C:\\folders\\final-project-abdullahmehta\\bld\\estimation_results\\trust_most_logit.pickle")
print(results.summary())