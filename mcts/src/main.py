import pyspiel
from open_spiel.python.bots import human

# test connect_four game
if __name__ == "__main__":
    game = pyspiel.load_game("connect_four")
    state = game.new_initial_state()
    bot = human.HumanBot()

    while not state.is_terminal():
        print("\n" + str(state))
        action = bot.step(state)
        state.apply_action(action)

    print("\n" + str(state))
    print("Scores:", state.returns())
