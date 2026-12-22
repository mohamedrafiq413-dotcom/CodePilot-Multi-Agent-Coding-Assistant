# Testing a shelf allocator with pytest

A shelf holds four cartons. The allocator returns the number of shelves required for a nonnegative carton count. The most useful examples sit on either side of a full shelf.

Use pytest.mark.parametrize with input and expected output pairs (0, 0), (3, 1), (4, 1) and (5, 2). The zero case catches a function that always reserves one shelf. The exact multiple catches a function that always adds one to the quotient.

If the contract rejects negative counts, check that separately with pytest.raises(ValueError). A negative input exercises validation, while an empty order is a valid request.
