-- 1. Churn Rate & Monthly Recurring Revenue (MRR) at Risk by Contract Type
SELECT
    contract_type,
    COUNT(*) AS total_customers,
    SUM(churned) AS churned_customers,
    ROUND(100.0 * AVG(churned), 2) AS churn_rate_pct,
    ROUND(SUM(CASE WHEN churned = 1 THEN monthly_charges ELSE 0 END), 2) AS lost_mrr_usd,
    ROUND(SUM(monthly_charges), 2) AS total_mrr_usd
FROM customers
GROUP BY contract_type
ORDER BY churn_rate_pct DESC;

-- 2. Support Ticket Escalation Impact on Churn
SELECT
    CASE
        WHEN support_tickets = 0 THEN '0 tickets'
        WHEN support_tickets BETWEEN 1 AND 2 THEN '1-2 tickets'
        WHEN support_tickets BETWEEN 3 AND 4 THEN '3-4 tickets'
        ELSE '5+ tickets'
    END AS ticket_bucket,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(churned), 2) AS churn_rate_pct,
    ROUND(AVG(usage_drop_pct), 1) AS avg_usage_drop_pct
FROM customers
GROUP BY ticket_bucket
ORDER BY churn_rate_pct ASC;

-- 3. Tenure Cohort Retention Summary
SELECT
    CASE
        WHEN tenure_months <= 6 THEN '01. 0-6m (Onboarding)'
        WHEN tenure_months <= 12 THEN '02. 7-12m (Growth)'
        WHEN tenure_months <= 24 THEN '03. 13-24m (Mature)'
        ELSE '04. 25m+ (Loyal)'
    END AS tenure_cohort,
    COUNT(*) AS cohort_size,
    ROUND(100.0 * (1.0 - AVG(churned)), 2) AS retention_rate_pct,
    ROUND(AVG(monthly_charges), 2) AS avg_arpu_usd
FROM customers
GROUP BY tenure_cohort
ORDER BY tenure_cohort ASC;

-- 4. A/B Test Retention Offer Summary
SELECT
    ab_group,
    COUNT(*) AS users,
    SUM(churned) AS churned_users,
    ROUND(100.0 * AVG(churned), 2) AS churn_rate_pct
FROM customers
GROUP BY ab_group;
