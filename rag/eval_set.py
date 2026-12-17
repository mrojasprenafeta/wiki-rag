"""Preguntas de evaluación. `passage` es un fragmento literal del artículo: un trozo acierta si lo contiene, así que
el tamaño de los trozos puede cambiar sin rehacer el conjunto. `None` = las fuentes no tienen la respuesta.

Las redactó el asistente que escribió el código, leyendo los trozos: revísalas antes de fiarte de los números.
"""

QUESTIONS: list[tuple[str, str | None, str | None]] = [
    # (pregunta, artículo, pasaje esperado)
    ("How many hearts does an octopus have?", "Octopus", "They have three hearts"),
    ("Why is the blood of octopuses bluish?", "Octopus", "gives the blood a bluish colour"),
    ("How wide can the eye of a giant squid get?", "Giant squid", "up to at least 27 cm"),
    ("Which squid in the Cranchiidae family carries hooks on its arms?", "Colossal squid",
     "the only member of Cranchiidae to display hooks"),
    ("What is the shape of a cuttlefish pupil?", "Cuttlefish", "W-shaped pupils"),
    ("What internal structure lets a cuttlefish control how it floats?", "Cuttlefish",
     "used for control of buoyancy"),
    ("How slow can the pulse of the largest whale become when it dives?", "Blue whale",
     "can drop to 2 beats per minute"),
    ("What amount of food does a typical blue whale need each day?", "Blue whale", "of krill a day"),
    ("Which animal has the biggest brain on the planet?", "Sperm whale", "the largest brain on Earth"),
    ("What waxy material from whale intestines is used in perfume?", "Sperm whale", "fixative in perfume"),
    ("Which pits let a white shark sense electricity?", "Great white shark", "ampullae of Lorenzini"),
    ("How many filter pads are in the mouth of a whale shark?", "Whale shark", "20 filter pads"),
    ("Which salamander can regrow lost limbs and even parts of its brain?", "Axolotl",
     "ability to regenerate body parts"),
    ("What happened to water bears that were sent into open space in 2007?", "Tardigrade", "FOTON-M3"),
    ("How does a male platypus defend itself with poison?", "Platypus", "spur on each hind foot"),
    ("How many electroreceptors are in a platypus bill?", "Platypus", "40,000 electroreceptors"),
    ("How quickly must a second hair be touched for a Venus flytrap to shut?", "Venus flytrap",
     "within (approximately) twenty seconds"),
    ("Where does the Venus flytrap grow in the wild?", "Venus flytrap", "wetlands of North Carolina"),
    ("Is a day on Venus longer than its year?", "Venus", "lasts longer than a Venusian year"),
    ("Since what year has the big storm on Jupiter been recorded?", "Jupiter", "recorded since 1831"),
    ("Which planet would float in water because it is so light for its size?", "Saturn", "less dense than water"),
    ("What is the name for being stretched apart when falling into a black hole?", "Black hole",
     "spaghettification"),
    ("When was the first direct picture of a black hole released?", "Black hole", "On 10 April 2019"),
    ("How many times per second does the fastest known pulsar rotate?", "Neutron star", "716"),
    ("How deep is the lowest point of the ocean trench near the Mariana Islands?", "Mariana Trench",
     "10,935"),
    ("Who were aboard the first crewed dive to the bottom of the Challenger Deep?", "Mariana Trench",
     "Don Walsh and Jacques Piccard"),
    # sin respuesta en las fuentes: el sistema debe decirlo
    ("What is the population of Tokyo?", None, None),
    ("Who won the 2022 FIFA World Cup?", None, None),
    ("How many bones does an adult human have?", None, None),
    ("How long can a narwhal tusk grow?", None, None),
    ("What price does a pet axolotl cost in a Chilean store?", None, None),
    ("How many hearts does a tardigrade have?", None, None),
]
