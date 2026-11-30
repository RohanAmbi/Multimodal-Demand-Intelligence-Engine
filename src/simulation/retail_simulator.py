"""
===============================================================================
Project : Multimodal Retail Demand Intelligence Platform
File    : retail_simulator.py

Purpose
-------
Generate a synthetic product-level weekly retail dataset for
price-demand analysis.

Simulation structure
--------------------
ArticleType
    ↓
ArticleType economic anchors
    ↓
Individual products
    ↓
104 weekly observations per product
    ↓
Price / Promotion / Season / Christmas
    ↓
Potential Demand
    ↓
Inventory Constraint
    ↓
Units Sold
    ↓
Revenue

Important
---------
The generated prices, demand levels, and elasticities are synthetic.
They are created to demonstrate an end-to-end retail demand intelligence
pipeline and should not be interpreted as real market estimates.

===============================================================================
"""

from __future__ import annotations

# Beginner note:
# This lets us write modern type hints such as tuple[bool, float].

from pathlib import Path

import numpy as np
import pandas as pd

from config import config
from src.utils.logger import logger


class RetailSimulator:
    """
    Generate synthetic weekly retail observations.

    We simulate at the PRODUCT level because each articleType contains
    many different products.

    However, products belonging to the same articleType receive broadly
    similar economic characteristics.

    Later, elasticity will be estimated and reported at the
    articleType level.
    """

    def __init__(self) -> None:
        """
        Store paths and simulation settings from config.py.

        Beginner note:
        __init__ does not generate any sales yet. It only remembers
        where the catalog lives, where to save the CSV, and which
        numbers (weeks, inventory, discounts) to use later.
        """

        logger.info(
            "Initializing synthetic retail simulator..."
        )

        # ==============================================================
        # Input
        # ==============================================================
        # filtered_styles.csv is the multimodal-stage catalog:
        # 23 articleTypes, each with enough products (>= 500).

        self.metadata_path = (
            config.paths.processed_data
            / config.dataset.metadata_file
        )

        # ==============================================================
        # Output
        # ==============================================================
        # mkdir(..., exist_ok=True): create data/synthetic/ if missing.

        self.output_dir = (
            config.paths.synthetic_data
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.output_path = (
            self.output_dir
            / "retail_transactions.csv"
        )

        # ==============================================================
        # Simulation Settings
        # ==============================================================
        # Copied from config.simulation so the rest of the class can
        # use short names like self.simulation_weeks.

        # 104 weeks = two full years of weekly rows per product.
        self.simulation_weeks = (
            config.simulation.simulation_weeks
        )

        # Starting stock for every product at week 1.
        self.initial_inventory = (
            config.simulation.initial_inventory
        )

        # When closing stock falls to this level, place a reorder.
        self.reorder_level = (
            config.simulation.reorder_level
        )

        # How many units arrive when a reorder lands.
        self.reorder_quantity = (
            config.simulation.reorder_quantity
        )

        # Delay before the reorder arrives (converted to weeks later).
        self.lead_time_days = (
            config.simulation.lead_time_days
        )

        # Chance that a given product-week is a "promotion" week.
        self.promotion_probability = (
            config.simulation.promotion_probability
        )

        # Discount used on promotion weeks (still capped by maximum_discount).
        self.promotion_discount = (
            config.simulation.promotion_discount
        )

        # Extra demand multiplier in Christmas weeks (weeks 50–52).
        self.holiday_multiplier = (
            config.simulation.holiday_multiplier
        )

        # Width of the random demand noise (e.g. 0.10 ≈ 10% wobble).
        self.demand_noise = (
            config.simulation.demand_noise
        )

        self.random_seed = (
            config.simulation.random_seed
        )

        # How many catalog products to keep (plan: 3,000).
        self.simulation_product_count = (
            config.simulation.simulation_product_count
        )

        # Floor / ceiling for weekly discount percentages (e.g. 0.00–0.20).
        self.minimum_discount = (
            config.simulation.minimum_discount
        )

        self.maximum_discount = (
            config.simulation.maximum_discount
        )

        # --------------------------------------------------------------
        # Random number generator
        # --------------------------------------------------------------
        #
        # default_rng(seed) is NumPy's modern random generator.
        # The same seed always draws the same "random" numbers, so
        # re-running the simulator produces the same CSV.
        #

        self.rng = np.random.default_rng(
            self.random_seed
        )

    # ==================================================================
    # Load Product Catalog
    # ==================================================================

    def load_products(
        self,
    ) -> pd.DataFrame:
        """
        Load products from filtered_styles.csv.

        We keep:
            id           -> becomes product_id in the weekly panel
            articleType  -> used to stratify and to set economic anchors
            gender       -> stored on each weekly row (later features)
            season       -> catalog season, compared to the calendar season

        Beginner note:
        This is the INPUT catalog only. No prices or sales exist yet.
        """

        logger.info(
            "Loading filtered product catalog..."
        )

        if not self.metadata_path.exists():

            raise FileNotFoundError(
                f"Filtered metadata not found:\n"
                f"{self.metadata_path}"
            )

        products = pd.read_csv(
            self.metadata_path,
            low_memory=False,
        )

        required_columns = [
            "id",
            "articleType",
            "gender",
            "season",
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in products.columns
        ]

        if missing_columns:

            raise ValueError(
                "Required columns are missing: "
                f"{missing_columns}"
            )

        products["id"] = (
            products["id"]
            .astype(str)
        )

        # A few catalog rows have a blank season (21 in filtered_styles).
        # Treat them as Summer so catalog_season is never missing in
        # the weekly panel. The 5 sampled products that failed
        # validation were a subset of these 21.
        missing_season_count = (
            products["season"]
            .isna()
            .sum()
        )

        if missing_season_count > 0:

            products["season"] = (
                products["season"]
                .fillna("Summer")
            )

            logger.info(
                f"Filled missing catalog season with Summer "
                f"for {missing_season_count:,} products."
            )

        logger.info(
            f"Products available : "
            f"{len(products):,}"
        )

        logger.info(
            f"ArticleTypes       : "
            f"{products['articleType'].nunique():,}"
        )

        return products

    # ==================================================================
    # Sample 3,000 Products
    # ==================================================================

    def sample_products(
        self,
        products: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Select approximately 3,000 products while preserving the
        original articleType proportions.

        Example
        -------
        If Tshirts represent approximately 20% of the catalog,
        they should also represent approximately 20% of our
        simulation sample.
        """

        logger.info(
            f"Sampling approximately "
            f"{self.simulation_product_count:,} products "
            "using proportional articleType stratification..."
        )

        if (
            self.simulation_product_count
            > len(products)
        ):

            raise ValueError(
                "simulation_product_count is larger "
                "than the available product catalog."
            )

        sampling_fraction = (
            self.simulation_product_count
            / len(products)
        )

        # groupby("articleType") splits the catalog into 23 piles
        # (Tshirts, Watches, ...). We sample from EACH pile separately
        # so the mix of types stays roughly the same as the full catalog.
        sampled_groups = []

        for _, group in products.groupby(
            "articleType"
        ):

            # round(...) can make the TOTAL slightly off 3,000
            # (e.g. 2,998 or 3,003). That is expected with proportional
            # sampling. Validation later checks products × weeks, not
            # that the count is exactly 3,000.
            number_to_sample = round(
                len(group)
                * sampling_fraction
            )

            # Every retained articleType should have at least one
            # product represented.
            number_to_sample = max(
                1,
                number_to_sample,
            )

            # We obviously cannot sample more products than exist.
            number_to_sample = min(
                number_to_sample,
                len(group),
            )

            sampled_group = group.sample(
                n=number_to_sample,
                random_state=self.random_seed,
            )

            sampled_groups.append(
                sampled_group
            )

        # Stack the 23 sampled piles back into one table.
        sampled_products = pd.concat(
            sampled_groups,
            ignore_index=True,
        )

        logger.info(
            f"Products selected : "
            f"{len(sampled_products):,}"
        )

        logger.info(
            f"ArticleTypes represented : "
            f"{sampled_products['articleType'].nunique():,}"
        )

        return sampled_products

    # ==================================================================
    # ArticleType Economic Anchors
    # ==================================================================

    def create_article_type_anchors(
        self,
        products: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Create synthetic economic characteristics for each articleType.

        Each articleType receives:

            typical_price
            typical_weekly_demand
            typical_elasticity

        These are synthetic anchors.

        Individual products will later vary around these values.
        """

        logger.info(
            "Creating articleType-level economic anchors..."
        )

        article_types = sorted(
            products["articleType"]
            .unique()
        )

        # --------------------------------------------------------------
        # Five synthetic price tiers (USD)
        # --------------------------------------------------------------
        # Defined ONCE, outside the loop. Each articleType maps to a
        # (minimum, maximum) band. The simulator then draws ONE typical
        # price for that type from inside its band.
        #
        # Old behaviour: every type used the same $20–$150 band, so
        # Socks and Watches could randomly get similar anchors.
        # New behaviour: Socks stay cheap, Watches stay expensive.
        #
        # These bands are still synthetic, not real market research.
        #
        price_tiers = {

            # Tier 1: Budget  ($8–$25)
            "Briefs": (8.0, 25.0),
            "Socks": (8.0, 25.0),
            "Flip Flops": (8.0, 25.0),

            # Tier 2: Value  ($15–$40)
            "Tshirts": (15.0, 40.0),
            "Tops": (15.0, 40.0),
            "Shorts": (15.0, 40.0),
            "Belts": (15.0, 40.0),
            "Wallets": (15.0, 40.0),

            # Tier 3: Mid  ($30–$70)
            "Shirts": (30.0, 70.0),
            "Kurtas": (30.0, 70.0),
            "Jeans": (30.0, 70.0),
            "Trousers": (30.0, 70.0),
            "Sandals": (30.0, 70.0),
            "Flats": (30.0, 70.0),
            "Sunglasses": (30.0, 70.0),

            # Tier 4: Premium  ($50–$110)
            "Casual Shoes": (50.0, 110.0),
            "Sports Shoes": (50.0, 110.0),
            "Formal Shoes": (50.0, 110.0),
            "Heels": (50.0, 110.0),
            "Backpacks": (50.0, 110.0),
            "Handbags": (50.0, 110.0),
            "Perfume and Body Mist": (50.0, 110.0),

            # Tier 5: High  ($75–$180)
            "Watches": (75.0, 180.0),
        }

        anchor_records = []

        for article_type in article_types:

            # ----------------------------------------------------------
            # Typical Price in USD
            # ----------------------------------------------------------
            #
            # Look up this type's band, then draw one number inside it.
            # Example: Tshirts -> (15.0, 40.0) -> maybe $22.47.
            # Every Tshirt product later jitters around THAT $22.47,
            # not around a fresh draw.
            #
            # If an articleType is missing from price_tiers, this line
            # raises KeyError. All 23 filtered types are listed above.
            #

            minimum_price, maximum_price = (
                price_tiers[article_type]
            )

            typical_price = self.rng.uniform(
                minimum_price,
                maximum_price,
            )

            # ----------------------------------------------------------
            # Typical Weekly Demand
            # ----------------------------------------------------------
            # "How many units would this type sell in a normal week
            #  at the anchor price, with no promo / season boost?"
            # Drawn once per articleType, then products jitter around it.

            typical_weekly_demand = (
                self.rng.uniform(
                    40.0,
                    120.0,
                )
            )

            # ----------------------------------------------------------
            # Typical Price Elasticity
            # ----------------------------------------------------------
            #
            # Negative elasticity means:
            #
            # price ↑ → demand ↓
            #

            typical_elasticity = (
                self.rng.uniform(
                    -2.0,
                    -0.6,
                )
            )

            anchor_records.append(
                {
                    "articleType": article_type,

                    "article_type_price_anchor": (
                        round(
                            typical_price,
                            2,
                        )
                    ),

                    "article_type_demand_anchor": (
                        round(
                            typical_weekly_demand,
                            2,
                        )
                    ),

                    "article_type_elasticity_anchor": (
                        round(
                            typical_elasticity,
                            4,
                        )
                    ),
                }
            )

        anchors = pd.DataFrame(
            anchor_records
        )

        logger.info(
            f"Created anchors for "
            f"{len(anchors):,} articleTypes."
        )

        return anchors

    # ==================================================================
    # Product-Level Economic Parameters
    # ==================================================================

    def assign_product_parameters(
        self,
        products: pd.DataFrame,
        anchors: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Give every product its own price, demand, and elasticity.

        Products from the same articleType are similar,
        but they are not identical.
        """

        logger.info(
            "Assigning product-level economic parameters..."
        )

        products = products.merge(
            anchors,
            on="articleType",
            how="left",
        )

        # merge copies the three anchor columns onto every product row
        # that shares that articleType. "left" keeps every sampled product.

        # --------------------------------------------------------------
        # Product Base Price
        # --------------------------------------------------------------
        #
        # Product price varies around the articleType price anchor.
        #
        # rng.normal(loc=1.0, scale=0.15) draws multipliers near 1.0.
        # About 68% of draws sit between 0.85 and 1.15, so a $30
        # Tshirt anchor becomes roughly $25–$35 for most products.
        #
        # Example:
        #
        # Tshirts anchor = $30
        #
        # Product A = $27
        # Product B = $32
        # Product C = $35
        #

        price_variation = (
            self.rng.normal(
                loc=1.0,
                scale=0.15,
                size=len(products),
            )
        )

        products["base_price"] = (
            products[
                "article_type_price_anchor"
            ]
            * price_variation
        )

        # Prevent unrealistic negative or tiny prices.
        products["base_price"] = (
            products["base_price"]
            .clip(
                lower=5.0
            )
            .round(2)
        )

        # --------------------------------------------------------------
        # Product Baseline Demand
        # --------------------------------------------------------------
        # Same idea as price: multiply the type's demand anchor by a
        # random factor near 1.0 (here 20% spread instead of 15%).
        # clip(lower=5.0) stops a bad draw from creating near-zero demand.

        demand_variation = (
            self.rng.normal(
                loc=1.0,
                scale=0.20,
                size=len(products),
            )
        )

        products["baseline_demand"] = (
            products[
                "article_type_demand_anchor"
            ]
            * demand_variation
        )

        products["baseline_demand"] = (
            products["baseline_demand"]
            .clip(
                lower=5.0
            )
            .round(2)
        )

        # --------------------------------------------------------------
        # Product Price Elasticity
        # --------------------------------------------------------------
        # Elasticity is ADDED as a small jitter (mean 0, sd 0.10),
        # not multiplied. A Tshirt anchor of -1.2 might become -1.05
        # or -1.35 for a specific SKU.
        #
        # clip keeps every product in a "sensible demand slopes down
        # when price rises" range: never positive, not insanely steep.

        elasticity_variation = (
            self.rng.normal(
                loc=0.0,
                scale=0.10,
                size=len(products),
            )
        )

        products["true_elasticity"] = (
            products[
                "article_type_elasticity_anchor"
            ]
            + elasticity_variation
        )

        products["true_elasticity"] = (
            products["true_elasticity"]
            .clip(
                lower=-2.5,
                upper=-0.3,
            )
            .round(4)
        )

        logger.info(
            "Product-level economic parameters assigned."
        )

        return products

    # ==================================================================
    # Determine Season
    # ==================================================================

    @staticmethod
    def get_season(
        week_of_year: int,
    ) -> str:
        """
        Convert week-of-year into one of four Western seasons.

        We use a simplified week-based definition because this is a
        synthetic retail simulator rather than a calendar application.
        """

        if 10 <= week_of_year <= 22:
            return "Spring"

        if 23 <= week_of_year <= 35:
            return "Summer"

        if 36 <= week_of_year <= 47:
            return "Fall"

        # Weeks 1–9 and 48–52 (and any leftover) count as Winter.
        # Christmas weeks 50–52 are still Winter; they get an EXTRA
        # holiday multiplier later, not a fifth season name.
        return "Winter"

    # ==================================================================
    # Season Effect
    # ==================================================================

    @staticmethod
    def get_season_multiplier(
        product_season: str,
        current_season: str,
    ) -> float:
        """
        Increase demand when the current season matches the product's
        catalog season.

        Example
        -------
        Summer product during Summer:
            demand multiplier > 1

        Summer product during Winter:
            demand multiplier < 1
        """

        product_season = str(
            product_season
        ).strip().lower()

        current_season = str(
            current_season
        ).strip().lower()

        if (
            product_season
            == current_season
        ):

            return 1.20

        # Catalog season is the product's "natural" season from styles.csv
        # (e.g. Summer apparel). 1.20 = +20% demand in-season,
        # 0.90 = -10% off-season. Fall/Winter in the CSV vs our week
        # buckets may not line up perfectly; that is acceptable noise.

        return 0.90

    # ==================================================================
    # Christmas Period
    # ==================================================================

    @staticmethod
    def is_christmas_period(
        week_of_year: int,
    ) -> bool:
        """
        Christmas is treated as a special event inside Winter.

        Weeks 50–52 receive the festive demand uplift.
        """

        return week_of_year in {
            50,
            51,
            52,
        }

    # ==================================================================
    # Weekly selling price
    # ==================================================================

    def generate_weekly_price(
        self,
        base_price: float,
    ) -> tuple[bool, float, float]:
        """
        Generate the selling price for one product-week.

        Promotion week:
            Apply the configured promotional discount.

        Normal week:
            Allow the price to vary slightly around the base price
            within approximately -5% to +5%.

        Returns
        -------
        tuple
            promotion_flag
            selling_price
            price_change_pct
        """

        is_promotion = (
            self.rng.random()
            < self.promotion_probability
        )

        if is_promotion:

            # Example:
            # Base price = $100
            # Promotion discount = 20%
            # Selling price = $80

            selling_price = (
                base_price
                * (1 - self.promotion_discount)
            )

        else:

            # Normal weeks fluctuate slightly around the base price.
            #
            # Example for $100 base price:
            #
            # multiplier 0.97 -> $97
            # multiplier 1.03 -> $103

            normal_price_multiplier = (
                self.rng.uniform(
                    0.95,
                    1.05,
                )
            )

            selling_price = (
                base_price
                * normal_price_multiplier
            )

        # --------------------------------------------------------------
        # Percentage change from the base/reference price
        # --------------------------------------------------------------
        #
        # Example:
        #
        # Base = $100
        # Selling = $95
        # price_change_pct = -0.05
        #
        # Base = $100
        # Selling = $103
        # price_change_pct = +0.03
        #

        price_change_pct = (
            (selling_price - base_price)
            / base_price
        )

        return (
            is_promotion,
            selling_price,
            price_change_pct,
        )

    # ==================================================================
    # Generate Weekly Product Panel
    # ==================================================================

    def generate_weekly_panel(
        self,
        products: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate 104 weekly observations for every sampled product.

        Beginner note:
        This is a nested loop:

            for each product:
                start with full inventory
                for each of 104 weeks:
                    maybe receive a reorder
                    set season / Christmas / weekly price
                    compute potential demand
                    sell min(demand, stock)
                    maybe place a new reorder
                    save one CSV row

        Nested Python loops over ~3,000 × 104 rows are slow-ish but
        fine for this project size. Inventory MUST be looped because
        this week's stock depends on last week's sales.
        """

        logger.info(
            "Generating weekly price-demand observations..."
        )

        records = []

        # Start on a Monday for convenience.
        # Week 1 of the panel is the week of 2025-01-06.
        # Year 2 continues from the same calendar into 2026.
        start_date = pd.Timestamp(
            "2025-01-06"
        )

        # Convert lead time into weeks.
        #
        # Current config:
        # 7 days → 1 simulation week.
        lead_time_weeks = max(
            1,
            int(
                np.ceil(
                    self.lead_time_days
                    / 7
                )
            ),
        )

        # --------------------------------------------------------------
        # Loop over individual products
        # --------------------------------------------------------------

        for _, product in products.iterrows():

            # iterrows() yields one product at a time as a Series.
            # inventory is LOCAL to this product and carries across
            # its 104 weeks. It is reset when we move to the next SKU.
            inventory = (
                self.initial_inventory
            )

            # Week number (1–104) when the next order will arrive.
            # None means "no order is currently in transit".
            replenishment_arrival_week = None

            for week_index in range(
                self.simulation_weeks
            ):

                # simulation_week: 1, 2, ... 104 across both years.
                simulation_week = (
                    week_index + 1
                )

                # week_of_year: 1–52, then 1–52 again in year 2.
                # Seasons and Christmas use THIS, not simulation_week,
                # so Christmas happens in both winters.
                week_of_year = (
                    (week_index % 52)
                    + 1
                )

                date = (
                    start_date
                    + pd.Timedelta(
                        weeks=week_index
                    )
                )

                # ------------------------------------------------------
                # Receive previously ordered inventory
                # ------------------------------------------------------

                replenishment_received = 0

                if (
                    replenishment_arrival_week
                    == simulation_week
                ):

                    inventory += (
                        self.reorder_quantity
                    )

                    replenishment_received = (
                        self.reorder_quantity
                    )

                    replenishment_arrival_week = None

                opening_inventory = inventory

                # ------------------------------------------------------
                # Current season
                # ------------------------------------------------------

                current_season = (
                    self.get_season(
                        week_of_year
                    )
                )

                season_multiplier = (
                    self.get_season_multiplier(
                        product["season"],
                        current_season,
                    )
                )

                # ------------------------------------------------------
                # Christmas
                # ------------------------------------------------------

                christmas_flag = (
                    self.is_christmas_period(
                        week_of_year
                    )
                )

                if christmas_flag:

                    holiday_effect = (
                        self.holiday_multiplier
                    )

                else:

                    holiday_effect = 1.0

                # ------------------------------------------------------
                # Weekly selling price
                # ------------------------------------------------------
                # Promo week: 20% off the base/reference price.
                # Normal week: selling price is base x 0.95–1.05
                # (can be ABOVE or below $100).

                base_price = float(
                    product["base_price"]
                )

                (
                    promotion_flag,
                    selling_price,
                    price_change_pct,
                ) = self.generate_weekly_price(
                    base_price
                )

                # ------------------------------------------------------
                # Price Effect
                # ------------------------------------------------------
                #
                # relative_price = selling / base.
                #   1.05 -> 5% above list, demand falls
                #   1.0  -> selling at the reference price
                #   0.8  -> 20% promo off, demand rises
                #
                # price_effect = relative_price ** elasticity
                #
                # Elasticity is negative, so a LOWER relative_price
                # RAISES demand. Example:
                #   elasticity = -1.2, relative_price = 0.8
                #   0.8 ** -1.2 ≈ 1.32  (about 32% more demand)
                #
                # If selling_price == base_price, relative_price is 1,
                # and 1 ** elasticity is always 1, so price does not
                # change demand that week.
                #

                relative_price = (
                    selling_price
                    / base_price
                )

                elasticity = float(
                    product["true_elasticity"]
                )

                price_effect = (
                    relative_price
                    ** elasticity
                )

                # ------------------------------------------------------
                # Random Demand Noise
                # ------------------------------------------------------

                noise_effect = (
                    self.rng.normal(
                        loc=1.0,
                        scale=self.demand_noise,
                    )
                )

                # Prevent an unusually extreme draw from creating
                # negative or unrealistic demand.
                noise_effect = max(
                    0.50,
                    noise_effect,
                )

                # ------------------------------------------------------
                # Potential Demand
                # ------------------------------------------------------

                potential_demand = (
                    float(
                        product[
                            "baseline_demand"
                        ]
                    )
                    * price_effect
                    * season_multiplier
                    * holiday_effect
                    * noise_effect
                )

                # Same formula as the plan:
                # baseline × price × season × Christmas × noise.
                # round + int turns it into whole units.
                # max(0, ...) is a safety net (should already be >= 0).

                potential_demand = max(
                    0,
                    int(
                        round(
                            potential_demand
                        )
                    ),
                )

                # ------------------------------------------------------
                # Actual Units Sold
                # ------------------------------------------------------
                #
                # We cannot sell more units than we physically have.
                #

                units_sold = min(
                    potential_demand,
                    inventory,
                )

                lost_demand = max(
                    0,
                    potential_demand
                    - units_sold,
                )

                inventory -= (
                    units_sold
                )

                closing_inventory = (
                    inventory
                )

                # ------------------------------------------------------
                # Inventory Reorder
                # ------------------------------------------------------

                reorder_placed = False

                if (
                    closing_inventory
                    <= self.reorder_level
                    and replenishment_arrival_week
                    is None
                ):

                    # Only one order can be in transit at a time.
                    # Arrival week is in the 1–104 simulation calendar,
                    # so an order placed in week 100 with 1-week lead
                    # arrives in week 101. Orders that would arrive
                    # after week 104 simply never show up (end of sim).
                    replenishment_arrival_week = (
                        simulation_week
                        + lead_time_weeks
                    )

                    reorder_placed = True

                # ------------------------------------------------------
                # Revenue
                # ------------------------------------------------------

                revenue = (
                    selling_price
                    * units_sold
                )

                # ------------------------------------------------------
                # Save product-week observation
                # ------------------------------------------------------

                records.append(
                    {
                        "product_id": (
                            product["id"]
                        ),

                        "date": date,

                        "simulation_week": (
                            simulation_week
                        ),

                        "week_of_year": (
                            week_of_year
                        ),

                        "articleType": (
                            product[
                                "articleType"
                            ]
                        ),

                        "gender": (
                            product["gender"]
                        ),

                        "catalog_season": (
                            product["season"]
                        ),

                        "current_season": (
                            current_season
                        ),

                        "christmas_flag": (
                            christmas_flag
                        ),

                        "promotion_flag": (
                            promotion_flag
                        ),

                        "base_price": (
                            round(
                                base_price,
                                2,
                            )
                        ),

                        "price_change_pct": (
                            round(
                                price_change_pct,
                                4,
                            )
                        ),

                        "selling_price": (
                            round(
                                selling_price,
                                2,
                            )
                        ),

                        "baseline_demand": (
                            round(
                                float(
                                    product[
                                        "baseline_demand"
                                    ]
                                ),
                                2,
                            )
                        ),

                        "true_elasticity": (
                            elasticity
                        ),

                        # Hidden simulator ground truth. Later we
                        # estimate elasticity from price and units_sold,
                        # then compare that estimate to this column.
                        # It is NOT something a real retailer would know.

                        "price_effect": (
                            round(
                                price_effect,
                                4,
                            )
                        ),

                        "season_multiplier": (
                            season_multiplier
                        ),

                        "holiday_multiplier": (
                            holiday_effect
                        ),

                        "potential_demand": (
                            potential_demand
                        ),

                        "opening_inventory": (
                            opening_inventory
                        ),

                        "replenishment_received": (
                            replenishment_received
                        ),

                        "units_sold": (
                            units_sold
                        ),

                        "lost_demand": (
                            lost_demand
                        ),

                        "closing_inventory": (
                            closing_inventory
                        ),

                        "reorder_placed": (
                            reorder_placed
                        ),

                        "revenue": (
                            round(
                                revenue,
                                2,
                            )
                        ),
                    }
                )

        data = pd.DataFrame(
            records
        )

        logger.info(
            f"Generated "
            f"{len(data):,} "
            "product-week observations."
        )

        return data

    # ==================================================================
    # Validate Simulation
    # ==================================================================

    def validate_simulation(
        self,
        data: pd.DataFrame,
        sampled_products: pd.DataFrame,
    ) -> None:
        """
        Run basic sanity checks before saving the synthetic dataset.
        """

        logger.info(
            "Validating synthetic retail dataset..."
        )

        # --------------------------------------------------------------
        # Expected row count
        # --------------------------------------------------------------

        expected_rows = (
            len(sampled_products)
            * self.simulation_weeks
        )

        if len(data) != expected_rows:

            raise ValueError(
                f"Unexpected simulation size. "
                f"Expected {expected_rows:,} rows, "
                f"received {len(data):,}."
            )

        # --------------------------------------------------------------
        # Missing values
        # --------------------------------------------------------------

        if data.isna().any().any():

            missing_values = (
                data.isna()
                .sum()
            )

            missing_values = (
                missing_values[
                    missing_values > 0
                ]
            )

            raise ValueError(
                "Missing values found in synthetic data:\n"
                f"{missing_values}"
            )

        # --------------------------------------------------------------
        # Prices
        # --------------------------------------------------------------

        if (
            data["selling_price"]
            <= 0
        ).any():

            raise ValueError(
                "Non-positive selling prices found."
            )

        # --------------------------------------------------------------
        # Demand / Sales
        # --------------------------------------------------------------

        if (
            data["potential_demand"]
            < 0
        ).any():

            raise ValueError(
                "Negative demand found."
            )

        if (
            data["units_sold"]
            < 0
        ).any():

            raise ValueError(
                "Negative units sold found."
            )

        # --------------------------------------------------------------
        # Inventory
        # --------------------------------------------------------------

        if (
            data["closing_inventory"]
            < 0
        ).any():

            raise ValueError(
                "Negative inventory found."
            )

        # --------------------------------------------------------------
        # Summary
        # --------------------------------------------------------------

        logger.info(
            f"Products simulated : "
            f"{data['product_id'].nunique():,}"
        )

        logger.info(
            f"ArticleTypes       : "
            f"{data['articleType'].nunique():,}"
        )

        logger.info(
            f"Weeks per product  : "
            f"{self.simulation_weeks}"
        )

        logger.info(
            f"Average price      : "
            f"${data['selling_price'].mean():.2f}"
        )

        logger.info(
            f"Average demand     : "
            f"{data['potential_demand'].mean():.2f}"
        )

        logger.info(
            f"Average units sold : "
            f"{data['units_sold'].mean():.2f}"
        )

        logger.info(
            f"Stockout rows      : "
            f"{(data['lost_demand'] > 0).sum():,}"
        )

        # A "stockout row" is a week where customers wanted more
        # units than were on the shelf (lost_demand > 0).

        logger.info(
            "Synthetic data validation passed."
        )

    # ==================================================================
    # Save Data
    # ==================================================================

    def save_data(
        self,
        data: pd.DataFrame,
    ) -> Path:
        """
        Save synthetic product-week data.
        """

        logger.info(
            "Saving synthetic retail dataset..."
        )

        data.to_csv(
            self.output_path,
            index=False,
        )

        logger.info(
            f"Synthetic retail data saved to:\n"
            f"{self.output_path}"
        )

        return self.output_path

    # ==================================================================
    # Run
    # ==================================================================

    def run(self) -> Path:
        """
        Execute complete synthetic retail simulation.

        Workflow
        --------
        Load filtered catalog
              ↓
        Sample ~3,000 products (proportional by articleType)
              ↓
        Draw articleType price / demand / elasticity anchors
              ↓
        Jitter those into product-level parameters
              ↓
        Simulate 104 weeks with inventory
              ↓
        Validate, then save retail_transactions.csv
        """

        logger.info("=" * 60)
        logger.info(
            "STARTING SYNTHETIC RETAIL SIMULATION"
        )
        logger.info("=" * 60)

        # Step 1
        products = (
            self.load_products()
        )

        # Step 2
        sampled_products = (
            self.sample_products(
                products
            )
        )

        # Step 3
        article_type_anchors = (
            self.create_article_type_anchors(
                sampled_products
            )
        )

        # Step 4
        sampled_products = (
            self.assign_product_parameters(
                sampled_products,
                article_type_anchors,
            )
        )

        # Step 5
        synthetic_data = (
            self.generate_weekly_panel(
                sampled_products
            )
        )

        # Step 6
        self.validate_simulation(
            synthetic_data,
            sampled_products,
        )

        # Step 7
        output_path = (
            self.save_data(
                synthetic_data
            )
        )

        logger.info("=" * 60)
        logger.info(
            "SYNTHETIC RETAIL SIMULATION COMPLETED"
        )
        logger.info("=" * 60)

        return output_path


if __name__ == "__main__":

    simulator = RetailSimulator()

    simulator.run()