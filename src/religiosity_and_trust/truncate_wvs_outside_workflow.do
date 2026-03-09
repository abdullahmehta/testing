*File to truncate WVS dataset

decode B_COUNTRY, gen(country)

keep if country=="Andorra" | country=="Armenia" | country=="Canada" | country=="Chile" | country=="Brazil" | country=="Bolivia" | country == "Colombia" | country=="Czechia" | country=="Ecuador" | country == "Germany" | country == "Greece" | country=="Guatemala" | country=="Mexico" | country=="Netherlands" | country=="Nicaragua" | country=="Peru" | country=="Puerto Rico" | country=="Romania" | country=="Russia" | country=="Serbia" | country=="Slovakia" | country=="Turkey" | country=="Ukraine" | country=="Great Britain" | country=="United States" | country=="Uruguay" | country =="Venezuela" | country =="Northern Ireland

drop country

