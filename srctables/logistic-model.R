library(stargazer)

# 1. Data Import and Preparation
data <- read.csv("~/Desktop/repo/srctables/data/data-logistic.csv")  # Load the dataset

# Ensure appropriate data types for the analysis:
data$treatment <- factor(data$treatment, levels=c(0,1), labels=c("zero","fair"))
data$role <- factor(data$role, levels=c("A","B"))  # Role as factor

data$is_ender_r1 <- factor(data$is_ender_r1, levels = c(0, 1))
data$is_ender_r2 <- factor(data$is_ender_r2, levels = c(0, 1))

data$strangers_r2 <- factor(data$strangers_r2, levels = c(0, 1))

data$diff <- as.factor(data$diff)


data$Sex <- factor(data$Sex, levels = c("Male", "Female"))
data$Age <- as.numeric(scale(data$Age))



# Split data by treatment group
data_zero <- subset(data, treatment == "zero")
data_fair <- subset(data, treatment == "fair")


################################################################################

## zero-end treatment

# Fit the logistic regression model
m_zero <- glm(diff ~ role + is_ender_r1 + is_ender_r2 + strangers_r2 + Sex + Age,
              data = data_zero, 
              family = binomial(link = "logit")
)

## Inspect coefficients and odds ratios (with CIs)
## Coefficients are log-odds changes for flipping a predictor from 0 to 1; 
## exp(coef) gives odds ratios.
summary(m_zero)
odds_ratios <- exp(coef(m_zero))
ci <- exp(confint(m_zero)) # profile-likelihood CIs
cbind(OR = odds_ratios, L = ci[,1], U = ci[,2])


## check on subset ended_round2 = 1

m_zero_ended_round2 <- glm(diff ~ role + is_ender_r1 + strangers_r2 + Sex + Age,
                           data = subset(data_zero, is_ender_r2 == 1), 
                           family = binomial(link = "logit")
)
summary(m_zero_ended_round2)
odds_ratios <- exp(coef(m_zero_ended_round2))
ci <- exp(confint(m_zero_ended_round2))     
cbind(OR = odds_ratios, L = ci[,1], U = ci[,2])



################################################################################
## fair-end treatment

# Fit the logistic regression model
m_fair <- glm(diff ~ role + is_ender_r1 + is_ender_r2 + strangers_r2 + Sex + Age,
              data = data_fair, 
              family = binomial(link = "logit")
)
summary(m_fair)
odds_ratios <- exp(coef(m_fair))
ci <- exp(confint(m_fair))
cbind(OR = odds_ratios, L = ci[,1], U = ci[,2])


## check on subset ended_round2 = 1

m_fair_ended_round2 <- glm(diff ~ role + is_ender_r1 + strangers_r2 + Sex + Age,
                           data = subset(data_fair, is_ender_r2 == 1), 
                           family = binomial(link = "logit")
)

summary(m_fair_ended_round2)
odds_ratios <- exp(coef(m_fair_ended_round2))
ci <- exp(confint(m_fair_ended_round2))
cbind(OR = odds_ratios, L = ci[,1], U = ci[,2])

stargazer(m_zero_ended_round2, 
          m_fair_ended_round2, 
          type = "latex", 
          title = "logistic-model",
          out="logistic-model.tex",
          column.labels = c("zero-end treatment", "fair-end treatment"),
          style="all"
)

