 # ============================================================
# AI BASED TRAVEL PLANNER (MULTI-USER)
# ============================================================

from collections import defaultdict

# ============================================================
# 1. KNOWLEDGE BASES
# ============================================================

PLACES_DB = {
    "Goa": [
        {"name": "Baga Beach", "tags": ["Beach", "Relax"], "rating": 4.5, "cost": 0},
        {"name": "Fort Aguada", "tags": ["Heritage"], "rating": 4.3, "cost": 30},
        {"name": "Dudhsagar Falls", "tags": ["Nature"], "rating": 4.8, "cost": 50},
    ],
    "Hyderabad": [
        {"name": "Charminar", "tags": ["Heritage"], "rating": 4.6, "cost": 25},
        {"name": "Golconda Fort", "tags": ["Heritage"], "rating": 4.5, "cost": 15},
        {"name": "Ramoji Film City", "tags": ["Entertainment"], "rating": 4.3, "cost": 1500},
    ]
}

FOOD_DB = {
    "Goa": [
        {"dish": "Fish Curry", "type": "Coastal", "veg": False, "price": 300},
        {"dish": "Bebinca", "type": "Dessert", "veg": True, "price": 150}
    ],
    "Hyderabad": [
        {"dish": "Hyderabadi Biryani", "type": "Mughal", "veg": False, "price": 250},
        {"dish": "Double ka Meetha", "type": "Dessert", "veg": True, "price": 120}
    ]
}

BEVERAGE_DB = {
    "Coastal": ["White Wine", "Beer"],
    "Mughal": ["Red Wine", "Kehwa"],
    "Dessert": ["Sweet Wine", "Tea"]
}

HOTEL_DB = {
    "budget": 1000,
    "mid": 4000,
    "luxury": 15000
}

TRANSPORT_DB = {
    "cab": 1500,
    "public": 300,
    "self_drive": 2500
}

# ============================================================
# 2. USER PROFILE
# ============================================================

class User:
    def __init__(self, name, city, days, budget, interests, veg, travel_mode):
        self.name = name
        self.city = city
        self.days = days
        self.budget = budget
        self.interests = interests
        self.veg = veg
        self.travel_mode = travel_mode


# ============================================================
# 3. RECOMMENDATION ENGINE
# ============================================================

class Recommender:

    def score_place(self, place, user):
        interest_score = len(set(place["tags"]) & set(user.interests)) * 2
        rating_score = place["rating"]
        cost_penalty = place["cost"] / 500
        return interest_score + rating_score - cost_penalty

    def recommend_places(self, user):
        places = PLACES_DB.get(user.city, [])
        scored = [(p, self.score_place(p, user)) for p in places]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [p[0] for p in scored]


# ============================================================
# 4. FOOD ENGINE
# ============================================================

class FoodEngine:

    def recommend(self, user):
        foods = FOOD_DB.get(user.city, [])
        if user.veg:
            foods = [f for f in foods if f["veg"]]

        enriched = []
        for f in foods:
            drinks = BEVERAGE_DB.get(f["type"], ["Water"])
            enriched.append({
                "dish": f["dish"],
                "price": f["price"],
                "pairing": drinks
            })
        return enriched


# ============================================================
# 5. ITINERARY BUILDER
# ============================================================

class ItineraryBuilder:

    def build(self, user, places, foods):
        itinerary = defaultdict(dict)

        for day in range(user.days):
            place = places[day % len(places)]
            food = foods[day % len(foods)] if foods else None

            itinerary[f"Day {day+1}"] = {
                "place": place,
                "food": food
            }

        return itinerary


# ============================================================
# 6. COST MODEL
# ============================================================

class CostModel:

    def estimate(self, user, itinerary):
        hotel_cost = HOTEL_DB.get("mid") * user.days   # simplified
        transport_cost = TRANSPORT_DB.get(user.travel_mode, 1000) * user.days

        place_cost = sum(day["place"]["cost"] for day in itinerary.values())
        food_cost = sum(day["food"]["price"] for day in itinerary.values() if day["food"])

        total = hotel_cost + transport_cost + place_cost + food_cost

        return {
            "hotel": hotel_cost,
            "transport": transport_cost,
            "places": place_cost,
            "food": food_cost,
            "total": total
        }


# ============================================================
# 7. MAIN TRAVEL PLANNER
# ============================================================

class TravelPlanner:

    def __init__(self):
        self.rec = Recommender()
        self.food = FoodEngine()
        self.itinerary = ItineraryBuilder()
        self.cost = CostModel()

    def generate(self, user):
        places = self.rec.recommend_places(user)
        foods = self.food.recommend(user)

        itinerary = self.itinerary.build(user, places, foods)
        cost = self.cost.estimate(user, itinerary)

        return itinerary, cost

    def display(self, user, itinerary, cost):
        print("\n" + "="*50)
        print(f"🧳 TRAVEL PLAN FOR {user.name.upper()}")
        print("="*50)

        print(f"Destination: {user.city}")
        print(f"Days: {user.days}")
        print(f"Interests: {', '.join(user.interests)}")
        print(f"Diet: {'Veg' if user.veg else 'Non-Veg'}")

        for day, details in itinerary.items():
            place = details["place"]
            print(f"\n{day}: {place['name']} ({place['rating']}⭐)")

            if details["food"]:
                f = details["food"]
                print(f"   🍽 Eat: {f['dish']} (₹{f['price']})")
                print(f"   🍷 Pair with: {', '.join(f['pairing'])}")

        print("\n💰 COST")
        for k, v in cost.items():
            print(f"{k.capitalize()}: ₹{v}")


# ============================================================
# 8. MULTI-USER EXECUTION (ABHI & HARSHINI)
# ============================================================

if __name__ == "__main__":

    planner = TravelPlanner()

    # User 1: Abhi
    abhi = User(
        name="Abhi",
        city="Goa",
        days=3,
        budget=25000,
        interests=["Beach", "Nature"],
        veg=False,
        travel_mode="cab"
    )

    # User 2: Harshini
    harshini = User(
        name="Harshini",
        city="Hyderabad",
        days=2,
        budget=15000,
        interests=["Heritage"],
        veg=True,
        travel_mode="public"
    )

    # Generate plans
    for user in [abhi, harshini]:
        itinerary, cost = planner.generate(user)
        planner.display(user, itinerary, cost)