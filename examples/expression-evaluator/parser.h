#ifndef PARSER_H
#define PARSER_H

#include "tokenizer.h"
#include "ast.h"
#include <vector>
#include <string>
#include <memory>
#include <cctype>

// Shunting-Yard parser that builds an AST

class Parser {
    std::vector<Token> tokens_;
    size_t pos_;

    Token current() const {
        if (pos_ < tokens_.size()) return tokens_[pos_];
        return Token(TokenType::EndOfFile);
    }

    Token advance() {
        Token t = current();
        if (pos_ < tokens_.size()) ++pos_;
        return t;
    }

    void expect(TokenType type, const std::string& context = "") {
        if (current().type != type) {
            std::string msg = "Expected ";
            switch (type) {
                case TokenType::Number:   msg += "number"; break;
                case TokenType::Plus:     msg += "+"; break;
                case TokenType::Minus:    msg += "-"; break;
                case TokenType::Star:     msg += "*"; break;
                case TokenType::Slash:    msg += "/"; break;
                case TokenType::Caret:    msg += "^"; break;
                case TokenType::LParen:   msg += "'('"; break;
                case TokenType::RParen:   msg += "')'"; break;
                default: msg += "token";
            }
            if (!context.empty()) msg += " in " + context;
            throw ParseError(msg);
        }
    }

    // Recursive descent following Shunting-Yard precedence:
    //   expr    -> term (('+'|'-') term)*
    //   term    -> unary (('*'|'/') unary)*
    //   unary   -> ('-')? power
    //   power   -> primary ('^' unary)?     // right-associative
    //   primary -> '(' expr ')' | number

    std::unique_ptr<AstNode> parseExpr() {
        auto node = parseTerm();
        while (current().type == TokenType::Plus || current().type == TokenType::Minus) {
            auto op = advance();
            auto rhs = parseTerm();
            if (op.type == TokenType::Plus)
                node = std::make_unique<BinaryOpNode>(BinaryOpNode::Add, std::move(node), std::move(rhs));
            else
                node = std::make_unique<BinaryOpNode>(BinaryOpNode::Sub, std::move(node), std::move(rhs));
        }
        return node;
    }

    std::unique_ptr<AstNode> parseTerm() {
        auto node = parseUnary();
        while (current().type == TokenType::Star || current().type == TokenType::Slash) {
            auto op = advance();
            auto rhs = parseUnary();
            if (op.type == TokenType::Star)
                node = std::make_unique<BinaryOpNode>(BinaryOpNode::Mul, std::move(node), std::move(rhs));
            else
                node = std::make_unique<BinaryOpNode>(BinaryOpNode::Div, std::move(node), std::move(rhs));
        }
        return node;
    }

    std::unique_ptr<AstNode> parseUnary() {
        if (current().type == TokenType::Minus) {
            advance();
            auto operand = parseUnary();  // right-recursive for unary
            return std::make_unique<BinaryOpNode>(BinaryOpNode::Sub,
                std::make_unique<NumberNode>(0), std::move(operand));
        }
        return parsePower();
    }

    std::unique_ptr<AstNode> parsePower() {
        auto node = parsePrimary();
        if (current().type == TokenType::Caret) {
            advance();
            auto rhs = parseUnary();  // right-associative: parse unary (not power) to allow chained ^
            node = std::make_unique<BinaryOpNode>(BinaryOpNode::Pow, std::move(node), std::move(rhs));
        }
        return node;
    }

    std::unique_ptr<AstNode> parsePrimary() {
        if (current().type == TokenType::Number) {
            auto val = advance().value;
            return std::make_unique<NumberNode>(val);
        }
        if (current().type == TokenType::LParen) {
            advance();
            auto node = parseExpr();
            expect(TokenType::RParen);
            advance();
            return node;
        }
        throw ParseError(std::string("Unexpected token: ") +
            std::string(1, static_cast<char>(current().type)));
    }

public:
    explicit Parser(std::vector<Token> tokens)
        : tokens_(std::move(tokens)), pos_(0) {}

    std::unique_ptr<AstNode> parse() {
        auto tree = parseExpr();
        if (current().type != TokenType::EndOfFile) {
            throw ParseError("Unexpected tokens after expression");
        }
        return tree;
    }
};

#endif // PARSER_H
