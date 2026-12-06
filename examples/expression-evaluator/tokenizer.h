#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <string>
#include <vector>
#include <stdexcept>
#include <cctype>
#include <optional>

enum class TokenType {
    Number,
    Plus,
    Minus,
    Star,
    Slash,
    Caret,     // exponentiation
    LParen,
    RParen,
    EndOfFile,
};

struct Token {
    TokenType type;
    double value;  // used when type == Number

    Token(TokenType t = TokenType::EndOfFile, double v = 0.0)
        : type(t), value(v) {}
};

class Tokenizer {
public:
    static std::vector<Token> tokenize(const std::string& input) {
        std::vector<Token> tokens;
        size_t i = 0;
        size_t len = input.size();

        while (i < len) {
            // Skip whitespace
            if (std::isspace(static_cast<unsigned char>(input[i]))) {
                ++i;
                continue;
            }

            // Number (integer or decimal)
            if (std::isdigit(static_cast<unsigned char>(input[i])) ||
                input[i] == '.') {
                size_t start = i;
                bool hasDot = false;
                while (i < len && (std::isdigit(static_cast<unsigned char>(input[i])) || input[i] == '.')) {
                    if (input[i] == '.') {
                        if (hasDot) throw std::invalid_argument("Invalid number: multiple decimals");
                        hasDot = true;
                    }
                    ++i;
                }
                std::string numStr = input.substr(start, i - start);
                try {
                    double val = std::stod(numStr);
                    tokens.emplace_back(TokenType::Number, val);
                } catch (...) {
                    throw std::invalid_argument("Invalid number: " + numStr);
                }
                continue;
            }

            switch (input[i]) {
                case '+': tokens.emplace_back(TokenType::Plus);        break;
                case '-': tokens.emplace_back(TokenType::Minus);       break;
                case '*': tokens.emplace_back(TokenType::Star);        break;
                case '/': tokens.emplace_back(TokenType::Slash);       break;
                case '^': tokens.emplace_back(TokenType::Caret);       break;
                case '(': tokens.emplace_back(TokenType::LParen);      break;
                case ')': tokens.emplace_back(TokenType::RParen);      break;
                default:  throw std::invalid_argument(std::string("Unexpected character: '") + input[i] + "'");
            }
            ++i;
        }

        tokens.emplace_back(TokenType::EndOfFile);
        return tokens;
    }
};

#endif // TOKENIZER_H
