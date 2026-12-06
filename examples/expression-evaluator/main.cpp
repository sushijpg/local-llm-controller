#include <iostream>
#include <string>
#include "tokenizer.h"
#include "parser.h"

int main() {
    std::cout << "Math Expression Evaluator" << std::endl;
    std::cout << "Supports: + - * / ^ () and unary minus" << std::endl;
    std::cout << "Type 'quit' to exit." << std::endl << std::endl;

    std::string line;
    while (true) {
        std::cout << "> ";
        if (!std::getline(std::cin, line)) break;

        if (line == "quit" || line == "exit") break;
        if (line.empty()) continue;

        try {
            auto tokens = Tokenizer::tokenize(line);
            Parser parser(std::move(tokens));
            auto tree = parser.parse();
            double result = tree->evaluate();
            std::cout << "= " << result << std::endl;
        } catch (const DivisionByZeroError& e) {
            std::cout << "Error: " << e.what() << std::endl;
        } catch (const ParseError& e) {
            std::cout << "Error: " << e.what() << std::endl;
        } catch (const std::exception& e) {
            std::cout << "Error: " << e.what() << std::endl;
        }
    }

    return 0;
}
