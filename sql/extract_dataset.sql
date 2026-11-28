-- Dành cho truy vấn trích xuất dữ liệu từ UKRoadSafety_DW_NoSK.
SELECT
    f.collision_id,
    d.[year],
    d.[month],
    f.[hour],
    d.day_of_week,
    d.is_weekend,
    f.is_rush_hour,
    d.season,
    f.urban_rural,
    f.road_type,
    f.speed_limit,
    f.is_junction,
    f.weather,
    f.surface,
    f.light,
    f.high_risk_environment,
    f.number_of_vehicles,
    f.severity
FROM dw.Fact_Collision AS f
INNER JOIN dw.Dim_Date AS d
    ON f.full_date = d.full_date
ORDER BY d.[year], f.collision_id;


