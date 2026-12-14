from reasoning_lab import NavigationTask


def main() -> None:
    task = NavigationTask(["pickup", "dock"], max_recovery_ticks=30)
    print(task.tick(0, localized=True, blocked=None))  # observe
    print(task.tick(33_333_333, localized=True, blocked=False))  # continue
    print(task.tick(66_666_667, localized=True, blocked=False, reached="pickup"))
    print(task.target)  # dock


if __name__ == "__main__":
    main()
